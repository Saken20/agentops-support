"""Offline hashed character n-gram embedder.

Used when no embedding model is configured (EMBED_MODEL empty) and by FakeLLM, so
dense retrieval stays deterministic and dependency-free in tests and evals.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence

_NON_WORD = re.compile(r"[^\w]+", re.UNICODE)


def _bucket(token: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "little")
    # sign bit reduces collision bias (feature hashing trick)
    return value % dim, 1.0 if (value >> 63) & 1 else -1.0


def hash_embed(text: str, dim: int = 384, ngram_range: tuple[int, int] = (3, 5)) -> list[float]:
    """L2-normalised vector of hashed char n-grams (word-boundary padded) + word unigrams."""
    vec = [0.0] * dim
    norm_text = _NON_WORD.sub(" ", text.lower()).strip()
    if not norm_text:
        return vec
    for word in norm_text.split():
        idx, sign = _bucket("w:" + word, dim)
        vec[idx] += 2.0 * sign
        padded = f" {word} "
        lo, hi = ngram_range
        for n in range(lo, hi + 1):
            for i in range(max(0, len(padded) - n + 1)):
                idx, sign = _bucket(padded[i : i + n], dim)
                vec[idx] += sign
    length = math.sqrt(sum(v * v for v in vec))
    return [v / length for v in vec] if length else vec


def hash_embed_many(texts: Sequence[str], dim: int = 384) -> list[list[float]]:
    return [hash_embed(t, dim) for t in texts]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0
