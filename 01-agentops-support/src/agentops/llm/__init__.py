"""LLM clients: OpenAI-compatible (Ollama/vLLM/API) and a deterministic fake."""

from __future__ import annotations

from agentops.core.config import Settings, get_settings
from agentops.core.protocols import LLMClient, PIIMasker
from agentops.llm.base import BaseLLM, extract_json, strip_think
from agentops.llm.client import OpenAICompatLLM
from agentops.llm.fake import FakeLLM, FakeRule
from agentops.llm.usage import compute_cost, record_usage, sum_usage, usage_scope

__all__ = [
    "BaseLLM",
    "FakeLLM",
    "FakeRule",
    "OpenAICompatLLM",
    "build_llm",
    "compute_cost",
    "extract_json",
    "record_usage",
    "strip_think",
    "sum_usage",
    "usage_scope",
]


def build_llm(settings: Settings | None = None, *, masker: PIIMasker | None = None) -> LLMClient:
    """Factory used by app wiring: LLM_PROVIDER=fake gives FakeLLM, else the real client."""
    s = settings or get_settings()
    if s.llm_provider == "fake":
        return FakeLLM(embed_dim=s.embed_dim)
    return OpenAICompatLLM(s, masker=masker)
