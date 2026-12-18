"""BM25 index, dense index, RRF fusion and the on-disk embedding cache."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from agentops.core.datasets import KBArticle
from agentops.core.types import Language
from agentops.rag.bm25 import BM25Index
from agentops.rag.dense import DenseIndex, EmbeddingCache, offline_embed_fn
from agentops.rag.fusion import rrf

# --------------------------------------------------------------------------- BM25


def test_bm25_ranks_matching_article_first(sample_kb: list[KBArticle]) -> None:
    index = BM25Index(sample_kb)
    assert len(index) == 6
    hits = index.search("оплата членского взноса", 3, lang=Language.RU)
    assert hits[0][0] == "KB-0002-ru"
    assert all(score > 0 for _, score in hits)
    assert [s for _, s in hits] == sorted((s for _, s in hits), reverse=True)


def test_bm25_returns_only_positive_matches(sample_kb: list[KBArticle]) -> None:
    index = BM25Index(sample_kb)
    assert index.search("weather forecast", 5) == []
    assert index.search("the and of", 5) == []  # stop-words only
    assert index.search("resident", 0) == []


def test_bm25_empty_corpus() -> None:
    index = BM25Index([])
    assert len(index) == 0
    assert index.search("anything", 3) == []


def test_bm25_kazakh_inflections_match(sample_kb: list[KBArticle]) -> None:
    hits = BM25Index(sample_kb).search("өтінімнің мерзімі", 2, lang=Language.KK)
    assert hits and hits[0][0] == "KB-0001-kk"


# --------------------------------------------------------------------------- fusion


def test_rrf_scores_and_order() -> None:
    fused = rrf([["a", "b", "c"], ["b", "a"]], k=60)
    scores = dict(fused)
    assert scores["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["c"] == pytest.approx(1 / 63)
    # equal scores tie-break by id for determinism
    assert [d for d, _ in fused] == ["a", "b", "c"]


def test_rrf_weights_duplicates_and_validation() -> None:
    fused = dict(rrf([["a"], ["b"]], k=0, weights=[1.0, 2.0]))
    assert fused == {"a": 1.0, "b": 2.0}
    # a duplicate inside one ranking counts once, at its best rank
    assert dict(rrf([["a", "a"]], k=0)) == {"a": 1.0}
    assert rrf([]) == []
    with pytest.raises(ValueError):
        rrf([["a"]], k=-1)
    with pytest.raises(ValueError):
        rrf([["a"]], weights=[1.0, 2.0])


# --------------------------------------------------------------------------- dense


async def test_dense_index_offline_search(sample_kb: list[KBArticle]) -> None:
    index = await DenseIndex(batch_size=4).build(sample_kb, offline_embed_fn(128))
    assert len(index) == 6
    assert index.dim == 128
    hits = await index.search("membership fee paid by card", 3)
    assert hits[0][0] == "KB-0002-en"
    assert all(0 < s <= 1.0 + 1e-9 for _, s in hits)
    assert await index.search("membership", 0) == []
    assert await index.search("?", 3) == []  # zero vector -> nothing


async def test_dense_index_empty_and_unbuilt() -> None:
    empty = await DenseIndex().build([], offline_embed_fn())
    assert empty.dim is None
    assert await empty.search("x") == []
    with pytest.raises(RuntimeError):
        await DenseIndex().embed_query("x")


async def test_dense_index_rejects_bad_embedders(sample_kb: list[KBArticle]) -> None:
    async def too_few(texts: Sequence[str]) -> list[list[float]]:
        return [[1.0, 0.0]]

    async def ragged(texts: Sequence[str]) -> list[list[float]]:
        return [[1.0] * (i + 1) for i in range(len(texts))]

    with pytest.raises(ValueError, match="vectors"):
        await DenseIndex().build(sample_kb, too_few)
    with pytest.raises(ValueError, match="dimensions"):
        await DenseIndex().build(sample_kb, ragged)


async def test_dense_index_uses_separate_query_embedder(sample_kb: list[KBArticle]) -> None:
    query_texts: list[str] = []
    base = offline_embed_fn(64)

    async def query_fn(texts: Sequence[str]) -> list[list[float]]:
        query_texts.extend(texts)
        return await base(texts)

    index = await DenseIndex().build(sample_kb, base, query_embed_fn=query_fn)
    await index.search("fee", 2)
    assert query_texts == ["fee"]


# --------------------------------------------------------------------------- cache


class _CountingEmbedder:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self._inner = offline_embed_fn(32)

    async def __call__(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return await self._inner(texts)


async def test_embedding_cache_roundtrip(tmp_path: Path) -> None:
    embedder = _CountingEmbedder()
    cache = EmbeddingCache(tmp_path / "cache", "model-a@http://x")
    fn = cache.wrap(embedder)
    first = await fn(["alpha", "beta"])
    again = await fn(["beta", "gamma"])
    assert embedder.calls == [["alpha", "beta"], ["gamma"]]
    assert again[0] == first[1]
    assert (cache.hits, cache.misses) == (1, 3)
    await cache.save()
    assert cache.path.is_file()

    # a fresh process re-uses the file and embeds nothing
    embedder2 = _CountingEmbedder()
    cache2 = EmbeddingCache(tmp_path / "cache", "model-a@http://x")
    vectors = await cache2.wrap(embedder2)(["alpha", "gamma"])
    assert embedder2.calls == []
    assert vectors[0] == first[0]
    await cache2.save()  # nothing dirty -> no-op


async def test_embedding_cache_is_namespaced_and_tolerates_corruption(tmp_path: Path) -> None:
    cache = EmbeddingCache(tmp_path, "model-a")
    await cache.wrap(_CountingEmbedder())(["alpha"])
    await cache.save()

    other = EmbeddingCache(tmp_path, "model-b")
    assert other.path != cache.path

    # same file but a different namespace inside -> ignored, re-embedded
    foreign = EmbeddingCache(tmp_path, "model-a")
    foreign.path.write_text(json.dumps({"namespace": "zzz", "vectors": {}}), encoding="utf-8")
    emb = _CountingEmbedder()
    await foreign.wrap(emb)(["alpha"])
    assert emb.calls == [["alpha"]]

    broken = EmbeddingCache(tmp_path, "model-a")
    broken.path.write_text("{not json", encoding="utf-8")
    emb2 = _CountingEmbedder()
    await broken.wrap(emb2)(["alpha"])
    assert emb2.calls == [["alpha"]]
    await broken.save()
    assert json.loads(broken.path.read_text(encoding="utf-8"))["namespace"] == "model-a"
