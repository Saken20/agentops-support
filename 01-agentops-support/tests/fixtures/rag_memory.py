"""Shared RAG / memory fixtures (see docs/CONTRACT.md section 4.C)."""

from __future__ import annotations

import fakeredis
import pytest

from agentops.core.config import Settings
from agentops.core.datasets import KBArticle
from agentops.memory import RedisMemoryStore
from agentops.rag import HybridRetriever


@pytest.fixture
async def retriever(sample_kb: list[KBArticle], settings: Settings) -> HybridRetriever:
    """HybridRetriever over ``sample_kb`` with offline (hashed n-gram) embeddings."""
    return await HybridRetriever.build(sample_kb, settings=settings)


@pytest.fixture
def memory_store(settings: Settings) -> RedisMemoryStore:
    return RedisMemoryStore(fakeredis.FakeAsyncRedis(), window=settings.memory_window)
