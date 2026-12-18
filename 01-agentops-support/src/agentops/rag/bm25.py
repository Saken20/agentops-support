"""Sparse lexical index over KB articles (rank_bm25 Okapi)."""

from __future__ import annotations

from collections.abc import Sequence

from rank_bm25 import BM25Okapi

from agentops.core.datasets import KBArticle
from agentops.core.types import Language
from agentops.rag.kb import index_text
from agentops.rag.text import tokenize

__all__ = ["BM25Index"]


class BM25Index:
    """BM25 over title(x2) + body + tags; documents are tokenized in their own language."""

    def __init__(
        self,
        articles: Sequence[KBArticle],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self._ids = [a.id for a in articles]
        corpus = [tokenize(index_text(a), a.lang) for a in articles]
        # rank_bm25 divides by the corpus size / average length, so guard the empty cases
        self._bm25 = BM25Okapi(corpus, k1=k1, b=b) if any(corpus) else None

    def __len__(self) -> int:
        return len(self._ids)

    def search(
        self, query: str, k: int = 10, *, lang: Language | None = None
    ) -> list[tuple[str, float]]:
        """``(article_id, score)`` best first; only articles sharing a query term (score > 0)."""
        if self._bm25 is None or k <= 0:
            return []
        q_tokens = tokenize(query, lang)
        if not q_tokens:
            return []
        scores = self._bm25.get_scores(q_tokens)
        ranked = sorted(
            ((doc_id, float(s)) for doc_id, s in zip(self._ids, scores, strict=True) if s > 0),
            key=lambda pair: (-pair[1], pair[0]),
        )
        return ranked[:k]
