"""Span helpers for LLM calls, tool calls and conversation turns.

Names and attribute keys come from ``agentops.core.telemetry``. ``OpenAICompatLLM`` and
``MCPCRMClient`` already emit their own spans; the ``Traced*`` wrappers are for clients
that do not (FakeLLM, local stubs) so offline runs produce the same trace shape.
"""

from __future__ import annotations

import functools
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Sequence
from contextlib import asynccontextmanager, contextmanager
from typing import Any, ParamSpec, TypeVar

from opentelemetry import trace
from opentelemetry.trace import Span, Status, StatusCode
from pydantic import BaseModel

from agentops.core import telemetry as tm
from agentops.core.protocols import ChatInput, CRMToolClient, LLMClient
from agentops.core.telemetry import traced_node
from agentops.core.types import LLMResponse, LLMUsage, ToolCall, ToolCaller, ToolResult, ToolSpec

__all__ = [
    "TracedCRMClient",
    "TracedLLM",
    "llm_span",
    "record_llm_usage",
    "record_tool_result",
    "set_turn_totals",
    "tool_span",
    "traced_node",
    "traced_tool",
    "turn_span",
]

_P = ParamSpec("_P")
_T = TypeVar("_T")
_M = TypeVar("_M", bound=BaseModel)

_LLM_TRACER = "agentops.llm"
_TOOL_TRACER = "agentops.tools"
_TURN_TRACER = "agentops.service"


def _tracer(name: str) -> trace.Tracer:
    # resolved per call so a provider installed after import is still picked up
    return trace.get_tracer(name)


def _mark_error(span: Span, exc: BaseException) -> None:
    span.record_exception(exc)
    span.set_status(Status(StatusCode.ERROR, str(exc)[:200]))


# --------------------------------------------------------------------------- LLM


def record_llm_usage(span: Span, usage: LLMUsage) -> None:
    """Token / latency / cost attributes on an LLM span."""
    span.set_attribute(tm.ATTR_LLM_MODEL, usage.model)
    span.set_attribute(tm.ATTR_LLM_INPUT_TOKENS, usage.prompt_tokens)
    span.set_attribute(tm.ATTR_LLM_OUTPUT_TOKENS, usage.completion_tokens)
    span.set_attribute(tm.ATTR_LATENCY_MS, usage.latency_ms)
    span.set_attribute(tm.ATTR_COST_USD, usage.cost_usd)


@contextmanager
def llm_span(
    tag: str,
    *,
    model: str = "",
    system: str = "openai_compatible",
    json_mode: bool = False,
    schema: str | None = None,
) -> Iterator[Span]:
    """Span ``llm.chat <tag>``; call :func:`record_llm_usage` inside with the response usage."""
    with _tracer(_LLM_TRACER).start_as_current_span(f"{tm.SPAN_LLM_CHAT} {tag}".strip()) as span:
        span.set_attribute(tm.ATTR_LLM_SYSTEM, system)
        span.set_attribute(tm.ATTR_LLM_TAG, tag)
        span.set_attribute(tm.ATTR_LLM_JSON_MODE, json_mode)
        if model:
            span.set_attribute(tm.ATTR_LLM_MODEL, model)
        if schema:
            span.set_attribute(tm.ATTR_LLM_SCHEMA, schema)
        try:
            yield span
        except Exception as exc:
            _mark_error(span, exc)
            raise


class TracedLLM:
    """``LLMClient`` decorator adding one span per chat call (tokens, cost, latency)."""

    def __init__(self, inner: LLMClient, *, system: str = "") -> None:
        self.inner = inner
        self.model = inner.model
        self._system = system or type(inner).__name__

    async def chat(
        self,
        messages: ChatInput,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
        tag: str = "",
    ) -> LLMResponse:
        with llm_span(tag, model=self.model, system=self._system, json_mode=json_mode) as span:
            resp = await self.inner.chat(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=json_mode,
                tag=tag,
            )
            record_llm_usage(span, resp.usage)
            return resp

    async def chat_structured(
        self,
        messages: ChatInput,
        schema: type[_M],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        retries: int = 1,
        tag: str = "",
    ) -> tuple[_M, LLMResponse]:
        with llm_span(
            tag, model=self.model, system=self._system, json_mode=True, schema=schema.__name__
        ) as span:
            parsed, resp = await self.inner.chat_structured(
                messages,
                schema,
                temperature=temperature,
                max_tokens=max_tokens,
                retries=retries,
                tag=tag,
            )
            record_llm_usage(span, resp.usage)
            return parsed, resp

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        with _tracer(_LLM_TRACER).start_as_current_span(tm.SPAN_LLM_EMBED) as span:
            span.set_attribute(tm.ATTR_LLM_MODEL, self.model)
            span.set_attribute("agentops.embed.count", len(texts))
            try:
                return await self.inner.embed(texts)
            except Exception as exc:
                _mark_error(span, exc)
                raise


# --------------------------------------------------------------------------- tools


def record_tool_result(span: Span, result: ToolResult) -> None:
    span.set_attribute(tm.ATTR_TOOL_OK, result.ok)
    span.set_attribute(tm.ATTR_LATENCY_MS, result.latency_ms)
    if result.error_code or result.error:
        span.set_attribute(tm.ATTR_TOOL_ERROR, result.error_code or result.error or "")


@asynccontextmanager
async def tool_span(
    name: str, args: dict[str, Any], *, requires_approval: bool = False
) -> AsyncIterator[Span]:
    """Span ``tool.<name>``; args are recorded PII-masked via ``masked_json``."""
    with _tracer(_TOOL_TRACER).start_as_current_span(f"{tm.SPAN_TOOL_PREFIX}{name}") as span:
        span.set_attribute(tm.ATTR_TOOL_NAME, name)
        span.set_attribute(tm.ATTR_TOOL_ARGS, tm.masked_json(args))
        span.set_attribute(tm.ATTR_TOOL_REQUIRES_APPROVAL, requires_approval)
        try:
            yield span
        except Exception as exc:
            _mark_error(span, exc)
            raise


def traced_tool(
    name: str,
) -> Callable[[Callable[_P, Awaitable[_T]]], Callable[_P, Awaitable[_T]]]:
    """Decorator for an async tool function; keyword args are recorded masked."""

    def decorator(fn: Callable[_P, Awaitable[_T]]) -> Callable[_P, Awaitable[_T]]:
        @functools.wraps(fn)
        async def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _T:
            started = time.perf_counter()
            async with tool_span(name, dict(kwargs)) as span:
                result = await fn(*args, **kwargs)
                span.set_attribute(
                    tm.ATTR_LATENCY_MS, round((time.perf_counter() - started) * 1000, 3)
                )
                if isinstance(result, ToolResult):
                    record_tool_result(span, result)
                else:
                    span.set_attribute(tm.ATTR_TOOL_OK, True)
                return result

        return wrapper

    return decorator


class TracedCRMClient:
    """``CRMToolClient`` decorator emitting a ``tool.<name>`` span per call."""

    def __init__(self, inner: CRMToolClient) -> None:
        self.inner = inner

    async def list_tools(self) -> list[ToolSpec]:
        return await self.inner.list_tools()

    async def call_tool(self, call: ToolCall, *, caller: ToolCaller | None = None) -> ToolResult:
        async with tool_span(
            call.name, call.args, requires_approval=call.requires_approval
        ) as span:
            result = await self.inner.call_tool(call, caller=caller)
            record_tool_result(span, result)
            return result


# --------------------------------------------------------------------------- turns


@contextmanager
def turn_span(conversation_id: str, channel: str) -> Iterator[Span]:
    """Root span of one conversation turn."""
    with _tracer(_TURN_TRACER).start_as_current_span(tm.SPAN_TURN) as span:
        span.set_attribute(tm.ATTR_CONVERSATION_ID, conversation_id)
        span.set_attribute(tm.ATTR_CHANNEL, channel)
        try:
            yield span
        except Exception as exc:
            _mark_error(span, exc)
            raise


def set_turn_totals(span: Span, usage: Sequence[LLMUsage], *, tool_calls: int = 0) -> None:
    """Per-turn LLM/tool totals (``ATTR_TURN_*``) from a ``usage_scope`` bucket."""
    span.set_attribute(tm.ATTR_TURN_LLM_CALLS, len(usage))
    span.set_attribute(tm.ATTR_TURN_INPUT_TOKENS, sum(u.prompt_tokens for u in usage))
    span.set_attribute(tm.ATTR_TURN_OUTPUT_TOKENS, sum(u.completion_tokens for u in usage))
    span.set_attribute(tm.ATTR_TURN_COST_USD, round(sum(u.cost_usd for u in usage), 8))
    span.set_attribute(tm.ATTR_TURN_TOOL_CALLS, tool_calls)
