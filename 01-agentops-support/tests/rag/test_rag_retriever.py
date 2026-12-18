"""HybridRetriever: fusion, language preference, translation de-dup, relevance, fallbacks."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from agentops.core.config import Settings
from agentops.core.datasets import KBArticle, write_jsonl
from agentops.core.errors import EmbeddingsUnavailableError, LLMError
from agentops.core.protocols import Retriever
from agentops.core.types import Language
from agentops.llm.fake import FakeLLM
from agentops.rag.retriever import (
    OFFLINE_EMBEDDER,
    HybridRetriever,
    load_retriever,
    relevance,
)

MIN_RELEVANCE = 0.2


def _cache_files(directory: Path) -> list[Path]:
    return list(directory.glob("embeddings-*.json"))


@pytest.fixture
async def retriever(sample_kb: list[KBArticle], settings: Settings) -> HybridRetriever:
    return await HybridRetriever.build(sample_kb, settings=settings)


def _article(group: str, lang: Language, title: str, body: str) -> KBArticle:
    return KBArticle(id=f"{group}-{lang.value}", group_id=group, lang=lang, title=title, body=body)


class _BrokenEmbedLLM(FakeLLM):
    """Embeddings fail: at build (``fail_build``) or only for later queries."""

    def __init__(self, *, fail_build: bool, exc: type[LLMError] = LLMError) -> None:
        super().__init__()
        self.fail_build = fail_build
        self.exc = exc
        self.built = False

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if self.fail_build or self.built:
            raise self.exc("embedding endpoint down")
        self.built = True
        return await super().embed(texts)


async def test_implements_retriever_protocol(retriever: HybridRetriever) -> None:
    assert isinstance(retriever, Retriever)
    assert len(retriever) == 6
    assert retriever.embedder == OFFLINE_EMBEDDER


@pytest.mark.parametrize(
    ("query", "lang", "expected"),
    [
        ("как получить статус резидента?", Language.RU, "KB-0001-ru"),
        ("сколько рассматривают заявку на резидентство", Language.RU, "KB-0001-ru"),
        ("как оплатить взнос", Language.RU, "KB-0002-ru"),
        ("резидент болу үшін не істеу керек?", Language.KK, "KB-0001-kk"),
        ("жарнаны қалай төлеймін", Language.KK, "KB-0002-kk"),
        ("how do I pay the membership fee?", Language.EN, "KB-0002-en"),
        ("how long is the review of my application", Language.EN, "KB-0001-en"),
    ],
)
async def test_in_domain_paraphrases_clear_the_gate(
    retriever: HybridRetriever, query: str, lang: Language, expected: str
) -> None:
    chunks = await retriever.search(query, lang=lang, k=2)
    top = chunks[0]
    assert top.article_id == expected
    assert top.relevance >= MIN_RELEVANCE
    assert top.bm25_rank == 1 and top.dense_rank == 1
    assert top.to_citation().article_id == expected


@pytest.mark.parametrize(
    ("query", "lang"),
    [
        ("помогите", Language.RU),
        ("hello", Language.EN),
        ("?", None),
        ("помогите, ничего не понятно", Language.RU),
        ("a question about that thing", Language.EN),
        ("сұрағым бар еді", Language.KK),
        ("what's the weather today", Language.EN),
    ],
)
async def test_vague_or_off_topic_queries_stay_below_the_gate(
    retriever: HybridRetriever, query: str, lang: Language | None
) -> None:
    chunks = await retriever.search(query, lang=lang, k=4)
    assert all(c.relevance < MIN_RELEVANCE for c in chunks)


async def test_one_chunk_per_translation_group(retriever: HybridRetriever) -> None:
    chunks = await retriever.search("резидент membership fee жарна", k=10)
    groups = [c.group_id for c in chunks]
    assert len(groups) == len(set(groups)) == 2
    assert all(0.0 <= c.relevance <= 1.0 for c in chunks)
    assert [c.score for c in chunks] == sorted((c.score for c in chunks), reverse=True)


async def test_lang_prefers_translation_for_cross_lingual_query(
    retriever: HybridRetriever,
) -> None:
    # English wording, Kazakh user: answer from the kk translation of the matched group
    chunks = await retriever.search("membership fee payment", lang=Language.KK, k=1)
    assert chunks[0].article_id == "KB-0002-kk"
    assert chunks[0].lang is Language.KK
    assert chunks[0].relevance >= MIN_RELEVANCE  # group-level match strength carries over


async def test_cross_lingual_fallback_when_translation_missing(settings: Settings) -> None:
    kb = [
        _article("KB-0001", Language.RU, "Парковка", "Парковка для резидентов бесплатная."),
        _article("KB-0001", Language.EN, "Parking", "Parking is free for residents."),
        _article("KB-0002", Language.KK, "Жарна", "Жарна 5 күн ішінде төленеді."),
    ]
    retriever = await HybridRetriever.build(kb, settings=settings)
    chunks = await retriever.search("parking for residents", lang=Language.KK, k=3)
    assert chunks[0].group_id == "KB-0001"
    assert chunks[0].lang in {Language.RU, Language.EN}


async def test_lang_boost_reorders_groups(settings: Settings) -> None:
    kb = [
        _article("KB-0001", Language.EN, "Office hours", "The office is open from 9 to 18."),
        _article("KB-0002", Language.RU, "Часы работы офиса", "Офис открыт с 9 до 18 office."),
    ]
    retriever = await HybridRetriever.build(kb, settings=settings)
    ru_first = await retriever.search("office 9 18", lang=Language.RU, k=2)
    en_first = await retriever.search("office 9 18", lang=Language.EN, k=2)
    assert ru_first[0].lang is Language.RU
    assert en_first[0].lang is Language.EN


async def test_degenerate_inputs(retriever: HybridRetriever, settings: Settings) -> None:
    assert await retriever.search("membership fee", k=0) == []
    assert await retriever.search("   ") == []
    empty = await HybridRetriever.build([], settings=settings)
    assert len(empty) == 0
    assert await empty.search("membership fee") == []


async def test_k_limits_results(retriever: HybridRetriever) -> None:
    assert len(await retriever.search("membership fee resident", k=1)) == 1


async def test_lang_none_uses_detected_language(retriever: HybridRetriever) -> None:
    chunks = await retriever.search("Мүшелік жарнаны қалай төлеуге болады?", k=1)
    assert chunks[0].group_id == "KB-0002"


def test_relevance_formula() -> None:
    assert relevance(None, None) == 0.0
    assert relevance(5.0, None) == pytest.approx(0.5)
    assert relevance(1.0, 0.9) == pytest.approx(0.9)
    assert relevance(-1.0, -0.3) == 0.0
    assert relevance(None, 1.5) == 1.0


# --------------------------------------------------------------------------- embeddings


async def test_model_embeddings_used_when_embed_model_set(
    sample_kb: list[KBArticle], settings: Settings
) -> None:
    llm = FakeLLM()
    s = settings.model_copy(update={"embed_model": "nomic-embed-text"})
    retriever = await HybridRetriever.build(sample_kb, llm=llm, settings=s)
    assert retriever.embedder == "nomic-embed-text"
    assert len(llm.embed_calls) == 1
    await retriever.search("membership fee", lang=Language.EN)
    assert llm.embed_calls[-1] == ["membership fee"]


async def test_offline_embedder_when_embed_model_unset(
    sample_kb: list[KBArticle], settings: Settings
) -> None:
    llm = FakeLLM()
    retriever = await HybridRetriever.build(sample_kb, llm=llm, settings=settings)
    assert retriever.embedder == OFFLINE_EMBEDDER
    assert llm.embed_calls == []


async def test_builds_llm_itself_when_none_given(
    sample_kb: list[KBArticle], settings: Settings
) -> None:
    s = settings.model_copy(update={"embed_model": "m"})  # LLM_PROVIDER=fake in tests
    retriever = await HybridRetriever.build(sample_kb, settings=s)
    assert retriever.embedder == "m"


@pytest.mark.parametrize("exc", [EmbeddingsUnavailableError, LLMError])
async def test_falls_back_to_offline_when_embeddings_fail_at_build(
    sample_kb: list[KBArticle], settings: Settings, exc: type[LLMError]
) -> None:
    s = settings.model_copy(update={"embed_model": "m"})
    llm = _BrokenEmbedLLM(fail_build=True, exc=exc)
    retriever = await HybridRetriever.build(sample_kb, llm=llm, settings=s)
    assert retriever.embedder == OFFLINE_EMBEDDER
    chunks = await retriever.search("membership fee", lang=Language.EN)
    assert chunks[0].article_id == "KB-0002-en"


async def test_degrades_to_bm25_when_query_embedding_fails(
    sample_kb: list[KBArticle], settings: Settings
) -> None:
    s = settings.model_copy(update={"embed_model": "m"})
    retriever = await HybridRetriever.build(
        sample_kb, llm=_BrokenEmbedLLM(fail_build=False), settings=s
    )
    chunks = await retriever.search("membership fee", lang=Language.EN)
    assert chunks[0].article_id == "KB-0002-en"
    assert chunks[0].dense_rank is None and chunks[0].bm25_rank == 1


async def test_embedding_cache_skips_reembedding(
    sample_kb: list[KBArticle], settings: Settings, tmp_path: Path
) -> None:
    s = settings.model_copy(update={"embed_model": "m"})
    first = FakeLLM()
    await HybridRetriever.build(sample_kb, llm=first, settings=s, cache_dir=tmp_path)
    assert first.embed_calls and _cache_files(tmp_path)

    second = FakeLLM()
    retriever = await HybridRetriever.build(sample_kb, llm=second, settings=s, cache_dir=tmp_path)
    assert second.embed_calls == []
    await retriever.search("fee")
    assert second.embed_calls == [["fee"]]  # queries always hit the live embedder


# --------------------------------------------------------------------------- loader


async def test_load_retriever_reads_kb_dir(
    tmp_path: Path, sample_kb: list[KBArticle], settings: Settings
) -> None:
    write_jsonl(tmp_path / "kb.jsonl", sample_kb)
    s = settings.model_copy(update={"kb_dir": tmp_path})
    retriever = await load_retriever(s)
    assert len(retriever) == 6
    chunks = await retriever.search("Оплата членского взноса", lang=Language.RU, k=1)
    assert chunks[0].article_id == "KB-0002-ru"


async def test_load_retriever_with_missing_kb_dir(tmp_path: Path, settings: Settings) -> None:
    s = settings.model_copy(update={"kb_dir": tmp_path / "missing"})
    retriever = await load_retriever(s)
    assert len(retriever) == 0
    assert await retriever.search("anything") == []


async def test_load_retriever_on_generated_kb(data_dir: Path, settings: Settings) -> None:
    kb_dir = data_dir / "kb"
    if not any(kb_dir.glob("*.jsonl")):
        pytest.skip("generated KB not present (run data/generate.py)")
    retriever = await load_retriever(settings.model_copy(update={"kb_dir": kb_dir}))
    assert len(retriever) > 0
    article = next(iter(retriever.articles.values()))
    chunks = await retriever.search(article.title, lang=article.lang, k=3)
    assert article.group_id in {c.group_id for c in chunks}
