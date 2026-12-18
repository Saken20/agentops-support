"""Hybrid BM25 + dense retriever with RRF, language preference and translation de-dup."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from agentops.core.config import Settings, get_settings
from agentops.core.datasets import KBArticle
from agentops.core.errors import LLMError
from agentops.core.lang import detect_language
from agentops.core.logging import get_logger
from agentops.core.protocols import LLMClient
from agentops.core.types import Language, RetrievedChunk
from agentops.rag.bm25 import BM25Index
from agentops.rag.dense import DenseIndex, EmbeddingCache, EmbedFn, offline_embed_fn
from agentops.rag.fusion import rrf
from agentops.rag.kb import load_kb_dir

__all__ = ["OFFLINE_EMBEDDER", "HybridRetriever", "load_retriever", "relevance"]

log = get_logger(__name__)

OFFLINE_EMBEDDER = "offline-hash-ngram"
# bm25 / (bm25 + 5): a query sharing ~2 distinctive terms with an article lands near 0.3-0.5
BM25_SATURATION = 5.0
# rule-based language guesses below this are too noisy to pick stemming rules from
_QUERY_LANG_MIN_CONF = 0.6


@dataclass(slots=True)
class _Candidate:
    article: KBArticle
    fused: float
    relevance: float
    bm25_rank: int | None
    dense_rank: int | None


class HybridRetriever:
    """Implements ``core.protocols.Retriever`` over an in-memory KB.

    One chunk == one article. Translations share a ``group_id``; results hold at most one
    article per group, preferring the requested language (cross-lingual fallback otherwise).
    """

    def __init__(
        self,
        articles: Sequence[KBArticle],
        bm25: BM25Index,
        dense: DenseIndex,
        *,
        rrf_k: int = 60,
        lang_boost: float = 0.3,
        embedder: str = OFFLINE_EMBEDDER,
    ) -> None:
        self.articles: dict[str, KBArticle] = {a.id: a for a in articles}
        self._by_group_lang: dict[tuple[str, Language], KBArticle] = {
            (a.group_id, a.lang): a for a in articles
        }
        self.bm25 = bm25
        self.dense = dense
        self.rrf_k = rrf_k
        self.lang_boost = lang_boost
        self.embedder = embedder

    def __len__(self) -> int:
        return len(self.articles)

    @classmethod
    async def build(
        cls,
        articles: Sequence[KBArticle],
        *,
        llm: LLMClient | None = None,
        settings: Settings | None = None,
        cache_dir: Path | None = None,
        lang_boost: float = 0.3,
    ) -> HybridRetriever:
        """Index ``articles``. Dense vectors come from ``llm.embed`` when EMBED_MODEL is set,
        otherwise (or if the embedding endpoint fails) from the offline hashed embedder.

        ``cache_dir`` enables the on-disk embedding cache (model embeddings only).
        """
        s = settings or get_settings()
        articles = list(articles)
        bm25 = BM25Index(articles)
        dense, embedder = await cls._build_dense(articles, s, llm, cache_dir)
        log.info(
            "rag_index_built",
            articles=len(articles),
            embedder=embedder,
            dim=dense.dim,
        )
        return cls(
            articles, bm25, dense, rrf_k=s.rag_rrf_k, lang_boost=lang_boost, embedder=embedder
        )

    @staticmethod
    async def _build_dense(
        articles: list[KBArticle],
        s: Settings,
        llm: LLMClient | None,
        cache_dir: Path | None,
    ) -> tuple[DenseIndex, str]:
        if s.embed_model:
            if llm is None:
                from agentops.llm import build_llm  # lazy: only needed for model embeddings

                llm = build_llm(s)
            model_fn: EmbedFn = llm.embed
            build_fn = model_fn
            cache: EmbeddingCache | None = None
            if cache_dir is not None:
                cache = EmbeddingCache(cache_dir, f"{s.embed_model}@{s.effective_embed_base_url}")
                build_fn = cache.wrap(model_fn)
            try:
                dense = await DenseIndex().build(articles, build_fn, query_embed_fn=model_fn)
            except LLMError as exc:
                log.warning("rag_embeddings_fallback", model=s.embed_model, error=str(exc))
            else:
                if cache is not None:
                    await cache.save()
                return dense, s.embed_model
        offline = await DenseIndex().build(articles, offline_embed_fn(s.embed_dim))
        return offline, OFFLINE_EMBEDDER

    def _query_lang(self, query: str, lang: Language | None) -> Language | None:
        if lang is not None:
            return lang
        guess, conf = detect_language(query)
        return guess if conf >= _QUERY_LANG_MIN_CONF else None

    async def _dense_hits(self, query: str, k: int) -> list[tuple[str, float]]:
        try:
            return await self.dense.search(query, k)
        except LLMError as exc:
            # embedding endpoint down mid-flight: degrade to BM25-only instead of failing
            log.warning("rag_dense_search_failed", error=str(exc))
            return []

    async def search(
        self, query: str, *, lang: Language | None = None, k: int = 4
    ) -> list[RetrievedChunk]:
        """Top-k chunks, best first. ``lang`` boosts (does not filter) that language."""
        if k <= 0 or not self.articles or not query.strip():
            return []
        # enough candidates that every translation of the top groups is seen
        n_cand = max(4 * k, 20)
        bm25_hits = self.bm25.search(query, n_cand, lang=self._query_lang(query, lang))
        dense_hits = await self._dense_hits(query, n_cand)
        candidates = self._fuse(bm25_hits, dense_hits, lang)
        chunks = self._collapse_groups(candidates, lang)[:k]
        log.debug(
            "rag_search",
            lang=lang.value if lang else None,
            bm25_hits=len(bm25_hits),
            dense_hits=len(dense_hits),
            returned=[c.article_id for c in chunks],
            top_relevance=round(chunks[0].relevance, 3) if chunks else None,
        )
        return chunks

    def _fuse(
        self,
        bm25_hits: list[tuple[str, float]],
        dense_hits: list[tuple[str, float]],
        lang: Language | None,
    ) -> list[_Candidate]:
        bm25_rank = {doc: i for i, (doc, _) in enumerate(bm25_hits, start=1)}
        dense_rank = {doc: i for i, (doc, _) in enumerate(dense_hits, start=1)}
        bm25_score = dict(bm25_hits)
        dense_score = dict(dense_hits)
        fused = rrf([[d for d, _ in bm25_hits], [d for d, _ in dense_hits]], k=self.rrf_k)
        out: list[_Candidate] = []
        for doc_id, score in fused:
            art = self.articles[doc_id]
            if lang is not None and art.lang is lang:
                score *= 1.0 + self.lang_boost
            out.append(
                _Candidate(
                    article=art,
                    fused=score,
                    relevance=relevance(bm25_score.get(doc_id), dense_score.get(doc_id)),
                    bm25_rank=bm25_rank.get(doc_id),
                    dense_rank=dense_rank.get(doc_id),
                )
            )
        return out

    def _collapse_groups(
        self, candidates: list[_Candidate], lang: Language | None
    ) -> list[RetrievedChunk]:
        """One chunk per translation group: the ``lang`` version if the KB has it."""
        groups: dict[str, list[_Candidate]] = {}
        for cand in candidates:
            groups.setdefault(cand.article.group_id, []).append(cand)
        chunks: list[RetrievedChunk] = []
        for group_id, members in groups.items():
            best = max(members, key=lambda c: (c.fused, c.relevance))
            chosen = best
            if lang is not None and best.article.lang is not lang:
                preferred = self._by_group_lang.get((group_id, lang))
                if preferred is not None:
                    own = next((m for m in members if m.article.id == preferred.id), None)
                    chosen = own or _Candidate(preferred, best.fused, 0.0, None, None)
            art = chosen.article
            chunks.append(
                RetrievedChunk(
                    article_id=art.id,
                    group_id=group_id,
                    lang=art.lang,
                    title=art.title,
                    text=art.body,
                    score=max(m.fused for m in members),
                    bm25_rank=chosen.bm25_rank,
                    dense_rank=chosen.dense_rank,
                    # translations carry the same facts, so the group's best match counts
                    relevance=max(m.relevance for m in members),
                )
            )
        chunks.sort(key=lambda c: (-c.score, -c.relevance, c.article_id))
        return chunks


def relevance(bm25: float | None, cosine: float | None) -> float:
    """Calibrated [0, 1] match strength: ``max(cosine, bm25 / (bm25 + 5))``."""
    lexical = bm25 / (bm25 + BM25_SATURATION) if bm25 and bm25 > 0 else 0.0
    dense = cosine or 0.0
    return min(1.0, max(0.0, lexical, dense))


async def load_retriever(
    settings: Settings | None = None,
    llm: LLMClient | None = None,
    *,
    cache_dir: Path | None = None,
) -> HybridRetriever:
    """HybridRetriever over ``settings.kb_dir`` (an empty KB yields an empty retriever)."""
    s = settings or get_settings()
    articles = load_kb_dir(s.kb_dir)
    return await HybridRetriever.build(articles, llm=llm, settings=s, cache_dir=cache_dir)
