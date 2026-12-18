"""Per-call LLM accounting: cost calculation and a context-scoped usage collector."""

from __future__ import annotations

import contextvars
from collections.abc import Iterator
from contextlib import contextmanager

from agentops.core.types import LLMUsage

_buckets: contextvars.ContextVar[tuple[list[LLMUsage], ...]] = contextvars.ContextVar(
    "agentops_llm_usage", default=()
)


def compute_cost(
    prompt_tokens: int, completion_tokens: int, *, per_1k_prompt: float, per_1k_completion: float
) -> float:
    return round(
        prompt_tokens / 1000 * per_1k_prompt + completion_tokens / 1000 * per_1k_completion, 8
    )


def record_usage(usage: LLMUsage) -> None:
    """Called by LLM clients after every request; no-op outside a usage_scope()."""
    for bucket in _buckets.get():
        bucket.append(usage)


@contextmanager
def usage_scope() -> Iterator[list[LLMUsage]]:
    """Collect every LLMUsage recorded inside the block (e.g. one conversation turn).

    Scopes nest: a record lands in every enclosing scope (turn inside an eval run).
    """
    bucket: list[LLMUsage] = []
    token = _buckets.set((*_buckets.get(), bucket))
    try:
        yield bucket
    finally:
        _buckets.reset(token)


def sum_usage(items: list[LLMUsage], model: str = "") -> LLMUsage:
    return LLMUsage(
        model=model or (items[-1].model if items else ""),
        prompt_tokens=sum(u.prompt_tokens for u in items),
        completion_tokens=sum(u.completion_tokens for u in items),
        latency_ms=round(sum(u.latency_ms for u in items), 3),
        cost_usd=round(sum(u.cost_usd for u in items), 8),
    )
