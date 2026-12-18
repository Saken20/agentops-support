"""Hybrid FAQ retrieval (BM25 + dense, RRF) over the kk/ru/en knowledge base."""

from __future__ import annotations

from agentops.rag.bm25 import BM25Index
from agentops.rag.dense import DenseIndex, EmbeddingCache, EmbedFn, offline_embed_fn
from agentops.rag.fusion import rrf
from agentops.rag.grounding import (
    NOT_FOUND,
    GroundedPrompt,
    build_grounded_prompt,
    format_sources,
    resolve_citations,
)
from agentops.rag.kb import article_text, content_hash, load_kb_dir
from agentops.rag.retriever import OFFLINE_EMBEDDER, HybridRetriever, load_retriever, relevance
from agentops.rag.text import normalize, stem, tokenize

__all__ = [
    "NOT_FOUND",
    "OFFLINE_EMBEDDER",
    "BM25Index",
    "DenseIndex",
    "EmbedFn",
    "EmbeddingCache",
    "GroundedPrompt",
    "HybridRetriever",
    "article_text",
    "build_grounded_prompt",
    "content_hash",
    "format_sources",
    "load_kb_dir",
    "load_retriever",
    "normalize",
    "offline_embed_fn",
    "relevance",
    "resolve_citations",
    "rrf",
    "stem",
    "tokenize",
]
