"""Tracing setup (OTLP -> Jaeger, in-memory for tests) and span helpers."""

from __future__ import annotations

from agentops.observability.spans import (
    TracedCRMClient,
    TracedLLM,
    llm_span,
    record_llm_usage,
    record_tool_result,
    set_turn_totals,
    tool_span,
    traced_node,
    traced_tool,
    turn_span,
)
from agentops.observability.tracing import (
    get_tracer_provider,
    setup_observability,
    setup_test_tracing,
    setup_tracing,
)

__all__ = [
    "TracedCRMClient",
    "TracedLLM",
    "get_tracer_provider",
    "llm_span",
    "record_llm_usage",
    "record_tool_result",
    "set_turn_totals",
    "setup_observability",
    "setup_test_tracing",
    "setup_tracing",
    "tool_span",
    "traced_node",
    "traced_tool",
    "turn_span",
]
