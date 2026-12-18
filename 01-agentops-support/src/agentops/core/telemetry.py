"""OpenTelemetry span/attribute naming shared by all modules.

Modules create spans with the plain OTel API (``trace.get_tracer(...)``), which is a
no-op until ``agentops.observability`` installs a provider. Keeping names here means
producers (llm, mcp_client, agents) and the exporter setup never import each other.
"""

from __future__ import annotations

import functools
import json
from collections.abc import Awaitable, Callable, Mapping
from enum import Enum
from typing import Any

from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

from agentops.core.logging import get_pii_masker

# span names: f"{SPAN_NODE_PREFIX}{node}", f"{SPAN_TOOL_PREFIX}{tool}", "llm.chat <tag>"
SPAN_TURN = "conversation.turn"
SPAN_NODE_PREFIX = "agent.node."
SPAN_TOOL_PREFIX = "tool."
SPAN_LLM_CHAT = "llm.chat"
SPAN_LLM_EMBED = "llm.embed"

# LLM (GenAI semantic conventions where they exist)
ATTR_LLM_SYSTEM = "gen_ai.system"
ATTR_LLM_MODEL = "gen_ai.request.model"
ATTR_LLM_INPUT_TOKENS = "gen_ai.usage.input_tokens"
ATTR_LLM_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
ATTR_LLM_TAG = "agentops.llm.tag"
ATTR_LLM_SCHEMA = "agentops.llm.schema"
ATTR_LLM_JSON_MODE = "agentops.llm.json_mode"
ATTR_LATENCY_MS = "agentops.latency_ms"
ATTR_COST_USD = "agentops.cost_usd"

# tools
ATTR_TOOL_NAME = "agentops.tool.name"
ATTR_TOOL_ARGS = "agentops.tool.args"  # JSON, PII-masked via masked_json()
ATTR_TOOL_OK = "agentops.tool.ok"
ATTR_TOOL_ERROR = "agentops.tool.error"
ATTR_TOOL_REQUIRES_APPROVAL = "agentops.tool.requires_approval"

# conversation / graph
ATTR_CONVERSATION_ID = "agentops.conversation_id"
ATTR_CHANNEL = "agentops.channel"
ATTR_NODE = "agentops.node"
ATTR_INTENT = "agentops.intent"
ATTR_LANGUAGE = "agentops.language"
ATTR_CONFIDENCE = "agentops.confidence"
ATTR_ESCALATED = "agentops.escalated"
ATTR_BLOCKED = "agentops.blocked"
ATTR_ROUTE = "agentops.route"
ATTR_ESCALATION_REASON = "agentops.escalation_reason"
ATTR_PARTICIPANT_ID = "agentops.participant_id"

# per-turn totals set on the SPAN_TURN span by ConversationService (from usage_scope)
ATTR_TURN_LLM_CALLS = "agentops.turn.llm_calls"
ATTR_TURN_INPUT_TOKENS = "agentops.turn.input_tokens"
ATTR_TURN_OUTPUT_TOKENS = "agentops.turn.output_tokens"
ATTR_TURN_COST_USD = "agentops.turn.cost_usd"
ATTR_TURN_TOOL_CALLS = "agentops.turn.tool_calls"

# node-result key -> span attribute, read by traced_node
_NODE_RESULT_ATTRS: dict[str, str] = {
    "intent": ATTR_INTENT,
    "language": ATTR_LANGUAGE,
    "confidence": ATTR_CONFIDENCE,
    "route": ATTR_ROUTE,
    "escalated": ATTR_ESCALATED,
    "blocked": ATTR_BLOCKED,
    "escalation_reason": ATTR_ESCALATION_REASON,
}

NodeFn = Callable[[Any], Awaitable[dict[str, Any]]]


def masked_json(value: Any) -> str:
    """JSON-encode ``value`` and mask PII with the masker installed for logging."""
    text = json.dumps(value, ensure_ascii=False, default=str)
    masker = get_pii_masker()
    return masker.mask(text) if masker is not None else text


def current_trace_id() -> str | None:
    """Hex trace id of the active span, or None when tracing is off."""
    ctx = trace.get_current_span().get_span_context()
    return format(ctx.trace_id, "032x") if ctx.is_valid else None


def _attr_value(value: Any) -> str | bool | int | float:
    if isinstance(value, Enum):
        return str(value.value)
    if isinstance(value, bool | int | float | str):
        return value
    return str(value)


def set_result_attributes(span: trace.Span, result: Mapping[str, Any]) -> None:
    for key, attr in _NODE_RESULT_ATTRS.items():
        value = result.get(key)
        if value is not None:
            span.set_attribute(attr, _attr_value(value))


def traced_node(name: str, *, tracer: trace.Tracer | None = None) -> Callable[[NodeFn], NodeFn]:
    """Wrap an async LangGraph node in span ``agent.node.<name>``.

    Lives in core so agents (producer) and observability (exporter) agree on one helper.
    """

    def decorator(fn: NodeFn) -> NodeFn:
        # proxy tracer: picks up whatever provider observability installs later
        node_tracer = tracer or trace.get_tracer("agentops.agents")

        @functools.wraps(fn)
        async def wrapper(state: Any) -> dict[str, Any]:
            with node_tracer.start_as_current_span(f"{SPAN_NODE_PREFIX}{name}") as span:
                span.set_attribute(ATTR_NODE, name)
                try:
                    result = await fn(state)
                except Exception as exc:
                    span.record_exception(exc)
                    span.set_status(Status(StatusCode.ERROR, str(exc)[:200]))
                    raise
                set_result_attributes(span, result)
                return result

        return wrapper

    return decorator
