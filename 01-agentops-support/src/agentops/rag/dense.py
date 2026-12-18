"""Dense (embedding) index + an on-disk embedding cache keyed by content hash."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import tempfile
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path

from agentops.core.datasets import KBArticle
from agentops.core.embeddings import hash_embed_many
from agentops.core.logging import get_logger
from agentops.rag.kb import article_text

__all__ = ["DenseIndex", "EmbedFn", "EmbeddingCache", "offline_embed_fn"]

EmbedFn = Callable[[Sequence[str]], Awaitable[list[list[float]]]]

log = get_logger(__name__)


def offline_embed_fn(dim: int = 384) -> EmbedFn:
    """Async wrapper over the hashed char n-gram embedder (no model needed)."""

    async def embed(texts: Sequence[str]) -> list[list[float]]:
        return hash_embed_many(texts, dim)

    return embed


def _unit(vec: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm else [0.0] * len(vec)


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


class DenseIndex:
    """Brute-force cosine search; the KB is a few hundred articles, so no ANN needed."""

    def __init__(self, *, batch_size: int = 32) -> None:
        self._ids: list[str] = []
        self._vectors: list[list[float]] = []
        self._embed_fn: EmbedFn | None = None
        self._batch_size = max(1, batch_size)

    def __len__(self) -> int:
        return len(self._ids)

    @property
    def dim(self) -> int | None:
        return len(self._vectors[0]) if self._vectors else None

    async def build(
        self,
        articles: Sequence[KBArticle],
        embed_fn: EmbedFn,
        *,
        query_embed_fn: EmbedFn | None = None,
    ) -> DenseIndex:
        """Embed every article (batched); queries use ``query_embed_fn`` or ``embed_fn``.

        Returns self, so ``index = await DenseIndex().build(...)`` works.
        """
        texts = [article_text(a) for a in articles]
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            out = await embed_fn(batch)
            if len(out) != len(batch):
                raise ValueError(f"embed_fn returned {len(out)} vectors for {len(batch)} texts")
            vectors.extend(_unit(v) for v in out)
        dims = {len(v) for v in vectors}
        if len(dims) > 1:
            raise ValueError(f"inconsistent embedding dimensions: {sorted(dims)}")
        self._ids = [a.id for a in articles]
        self._vectors = vectors
        self._embed_fn = query_embed_fn or embed_fn
        return self

    async def embed_query(self, query: str) -> list[float]:
        if self._embed_fn is None:
            raise RuntimeError("DenseIndex.build() must be awaited before search()")
        (vec,) = await self._embed_fn([query])
        return _unit(vec)

    async def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        """``(article_id, cosine)`` best first; non-positive similarities are dropped."""
        if not self._ids or k <= 0:
            return []
        return self.search_vector(await self.embed_query(query), k)

    def search_vector(self, qvec: Sequence[float], k: int = 10) -> list[tuple[str, float]]:
        if not any(qvec):
            return []
        scored = [
            (doc_id, _dot(qvec, vec)) for doc_id, vec in zip(self._ids, self._vectors, strict=True)
        ]
        ranked = sorted(((d, s) for d, s in scored if s > 0.0), key=lambda p: (-p[1], p[0]))
        return ranked[:k]


class EmbeddingCache:
    """Per-text embedding cache persisted as one JSON file per embedder ``namespace``.

    Entries are keyed by sha256 of the text, so editing one article re-embeds only it.
    """

    def __init__(self, cache_dir: Path, namespace: str) -> None:
        safe_ns = hashlib.sha256(namespace.encode("utf-8")).hexdigest()[:16]
        self.path = cache_dir / f"embeddings-{safe_ns}.json"
        self.namespace = namespace
        self._data: dict[str, list[float]] | None = None
        self._dirty = False
        self.hits = 0
        self.misses = 0

    @staticmethod
    def key(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _load(self) -> dict[str, list[float]]:
        if self._data is None:
            self._data = {}
            if self.path.is_file():
                try:
                    raw = json.loads(self.path.read_text(encoding="utf-8"))
                    if raw.get("namespace") == self.namespace:
                        self._data = {str(k): list(v) for k, v in raw["vectors"].items()}
                except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                    # a corrupt cache only costs a re-embed
                    log.warning("rag_embed_cache_unreadable", path=str(self.path), error=str(exc))
        return self._data

    def wrap(self, embed_fn: EmbedFn) -> EmbedFn:
        """An EmbedFn that serves cached vectors and embeds only the misses."""

        async def cached(texts: Sequence[str]) -> list[list[float]]:
            data = self._data if self._data is not None else await asyncio.to_thread(self._load)
            keys = [self.key(t) for t in texts]
            missing = [i for i, k in enumerate(keys) if k not in data]
            self.hits += len(texts) - len(missing)
            self.misses += len(missing)
            if missing:
                fresh = await embed_fn([texts[i] for i in missing])
                for i, vec in zip(missing, fresh, strict=True):
                    data[keys[i]] = [float(x) for x in vec]
                self._dirty = True
            return [data[k] for k in keys]

        return cached

    async def save(self) -> None:
        """Atomically write the cache file if anything changed."""
        if not self._dirty or self._data is None:
            return
        payload = json.dumps({"namespace": self.namespace, "vectors": self._data})
        await asyncio.to_thread(self._write, payload)
        self._dirty = False

    def _write(self, payload: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(tmp, self.path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
