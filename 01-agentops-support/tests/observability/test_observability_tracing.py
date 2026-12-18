from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SpanExporter
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from agentops.core import telemetry as tm
from agentops.core.config import Settings
from agentops.core.logging import get_pii_masker, set_pii_masker
from agentops.core.protocols import CRMToolClient, LLMClient
from agentops.core.types import RouterDecision, ToolCall, ToolResult
from agentops.llm.fake import FakeLLM
from agentops.llm.usage import usage_scope
from agentops.observability import (
    TracedCRMClient,
    TracedLLM,
    get_tracer_provider,
    llm_span,
    setup_observability,
    setup_test_tracing,
    setup_tracing,
    tool_span,
    traced_node,
    traced_tool,
)
from agentops.observability import tracing as tracing_mod
from tests.api.fakes import FakeCRM, FakeMasker


@pytest.fixture
def spans() -> Iterator[InMemorySpanExporter]:
    exporter = setup_test_tracing()
    exporter.clear()
    yield exporter
    exporter.clear()


@pytest.fixture
def masker() -> Iterator[FakeMasker]:
    previous = get_pii_masker()
    m = FakeMasker()
    set_pii_masker(m)
    yield m
    set_pii_masker(previous)


def _attrs(exporter: InMemorySpanExporter, name: str) -> dict[str, Any]:
    span = next(s for s in exporter.get_finished_spans() if s.name == name)
    return dict(span.attributes or {})


# --------------------------------------------------------------------------- setup


def test_setup_tracing_disabled_returns_none(settings: Settings) -> None:
    assert not settings.otel_enabled
    assert setup_tracing(settings) is None


def test_setup_test_tracing_is_singleton() -> None:
    first = setup_test_tracing()
    assert setup_test_tracing() is first
    assert isinstance(get_tracer_provider(), TracerProvider)


def test_setup_tracing_with_exporter_is_idempotent(
    settings: Settings, spans: InMemorySpanExporter
) -> None:
    extra = InMemorySpanExporter()
    provider = setup_tracing(settings, exporter=extra)
    assert provider is not None and provider is get_tracer_provider()
    assert setup_tracing(settings, exporter=extra) is provider  # attached once
    with provider.get_tracer("t").start_as_current_span("once"):
        pass
    assert [s.name for s in extra.get_finished_spans()] == ["once"]
    extra.shutdown()


def test_setup_tracing_otlp_when_enabled(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    created: list[dict[str, Any]] = []

    class DummyOTLP(SpanExporter):
        def __init__(self, **kwargs: Any) -> None:
            created.append(kwargs)

        def export(self, spans: Any) -> Any:
            from opentelemetry.sdk.trace.export import SpanExportResult

            return SpanExportResult.SUCCESS

    import opentelemetry.exporter.otlp.proto.grpc.trace_exporter as grpc_exp

    monkeypatch.setattr(grpc_exp, "OTLPSpanExporter", DummyOTLP)
    monkeypatch.setattr(tracing_mod, "_otlp_endpoints", set())
    enabled = settings.model_copy(
        update={"otel_enabled": True, "otel_exporter_otlp_endpoint": "http://jaeger:4317"}
    )
    assert setup_tracing(enabled) is not None
    assert setup_tracing(enabled) is not None  # same endpoint: not attached twice
    assert created == [{"endpoint": "http://jaeger:4317", "insecure": True}]


def test_setup_observability_configures_logging(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[Any, dict[str, Any]]] = []
    traced: list[Settings] = []

    def fake_configure(level: Any, **kwargs: Any) -> None:
        calls.append((level, kwargs))

    monkeypatch.setattr(tracing_mod, "configure_logging", fake_configure)
    monkeypatch.setattr(tracing_mod, "setup_tracing", lambda s: traced.append(s))
    setup_observability(settings)
    ((level, kwargs),) = calls
    assert level == settings.log_level and kwargs["json"] is settings.log_json
    assert traced == [settings]


# --------------------------------------------------------------------------- LLM spans


async def test_traced_llm_records_tokens_cost_latency(spans: InMemorySpanExporter) -> None:
    inner = FakeLLM(cost_per_1k_tokens=1.0)
    llm = TracedLLM(inner)
    assert isinstance(llm, LLMClient)
    with usage_scope() as usage:
        resp = await llm.chat([{"role": "user", "content": "hello world"}], tag="faq_answer")
        decision, sresp = await llm.chat_structured(
            [{"role": "user", "content": "статус заявки"}], RouterDecision, tag="router"
        )
    assert resp.content == "OK"
    assert decision.intent.value == "application_status"
    assert len(usage) == 2

    chat = _attrs(spans, f"{tm.SPAN_LLM_CHAT} faq_answer")
    assert chat[tm.ATTR_LLM_INPUT_TOKENS] == resp.usage.prompt_tokens
    assert chat[tm.ATTR_LLM_OUTPUT_TOKENS] == resp.usage.completion_tokens
    assert (
        chat[tm.ATTR_COST_USD] == pytest.approx(resp.usage.cost_usd) and chat[tm.ATTR_COST_USD] > 0
    )
    assert tm.ATTR_LATENCY_MS in chat
    assert chat[tm.ATTR_LLM_TAG] == "faq_answer" and chat[tm.ATTR_LLM_SYSTEM] == "FakeLLM"
    assert chat[tm.ATTR_LLM_MODEL] == "fake-llm"

    structured = _attrs(spans, f"{tm.SPAN_LLM_CHAT} router")
    assert structured[tm.ATTR_LLM_SCHEMA] == "RouterDecision"
    assert structured[tm.ATTR_LLM_JSON_MODE] is True
    assert structured[tm.ATTR_COST_USD] == pytest.approx(sresp.usage.cost_usd)


async def test_traced_llm_embed_and_error(spans: InMemorySpanExporter) -> None:
    llm = TracedLLM(FakeLLM(default=None))
    vectors = await llm.embed(["a", "b"])
    assert len(vectors) == 2
    assert _attrs(spans, tm.SPAN_LLM_EMBED)["agentops.embed.count"] == 2

    from agentops.core.errors import LLMError

    with pytest.raises(LLMError):
        await llm.chat([{"role": "user", "content": "x"}], tag="boom")
    span = next(s for s in spans.get_finished_spans() if s.name == f"{tm.SPAN_LLM_CHAT} boom")
    assert span.status.status_code is StatusCode.ERROR


async def test_traced_llm_embed_error(spans: InMemorySpanExporter) -> None:
    class NoEmbed(FakeLLM):
        async def embed(self, texts: Any) -> list[list[float]]:
            raise RuntimeError("no embeddings")

    with pytest.raises(RuntimeError):
        await TracedLLM(NoEmbed()).embed(["x"])
    span = next(s for s in spans.get_finished_spans() if s.name == tm.SPAN_LLM_EMBED)
    assert span.status.status_code is StatusCode.ERROR


def test_llm_span_context_manager(spans: InMemorySpanExporter) -> None:
    with llm_span("judge", model="m", schema="Verdict") as span:
        span.set_attribute(tm.ATTR_COST_USD, 0.01)
    attrs = _attrs(spans, f"{tm.SPAN_LLM_CHAT} judge")
    assert attrs[tm.ATTR_LLM_MODEL] == "m" and attrs[tm.ATTR_LLM_SCHEMA] == "Verdict"


# --------------------------------------------------------------------------- tool spans


async def test_traced_crm_client_masks_args(
    spans: InMemorySpanExporter, masker: FakeMasker
) -> None:
    crm = TracedCRMClient(FakeCRM())
    assert isinstance(crm, CRMToolClient)
    assert await crm.list_tools()
    call = ToolCall(name="create_ticket", args={"subject": "call me +77011234567"})
    result = await crm.call_tool(call)
    assert result.ok
    attrs = _attrs(spans, f"{tm.SPAN_TOOL_PREFIX}create_ticket")
    assert attrs[tm.ATTR_TOOL_NAME] == "create_ticket"
    assert "+77011234567" not in attrs[tm.ATTR_TOOL_ARGS]
    assert json.loads(attrs[tm.ATTR_TOOL_ARGS]) == {"subject": "call me [PHONE]"}
    assert attrs[tm.ATTR_TOOL_OK] is True and attrs[tm.ATTR_LATENCY_MS] == 1.5


async def test_tool_span_records_errors(spans: InMemorySpanExporter) -> None:
    failing = FakeCRM(
        {
            "book_slot": ToolResult(
                call_id="x", name="book_slot", ok=False, error_code="conflict", error="taken"
            )
        }
    )
    result = await TracedCRMClient(failing).call_tool(ToolCall(name="book_slot", args={}))
    assert not result.ok
    assert _attrs(spans, f"{tm.SPAN_TOOL_PREFIX}book_slot")[tm.ATTR_TOOL_ERROR] == "conflict"

    with pytest.raises(ValueError):
        async with tool_span("explode", {}):
            raise ValueError("bad")
    span = next(s for s in spans.get_finished_spans() if s.name == f"{tm.SPAN_TOOL_PREFIX}explode")
    assert span.status.status_code is StatusCode.ERROR


async def test_traced_tool_decorator(spans: InMemorySpanExporter, masker: FakeMasker) -> None:
    @traced_tool("lookup")
    async def lookup(*, email: str) -> dict[str, str]:
        return {"found": email}

    @traced_tool("lookup_result")
    async def lookup_result(*, q: str) -> ToolResult:
        return ToolResult(call_id="c", name="lookup_result", ok=False, error_code="not_found")

    assert await lookup(email="a@example.kz") == {"found": "a@example.kz"}
    attrs = _attrs(spans, f"{tm.SPAN_TOOL_PREFIX}lookup")
    assert json.loads(attrs[tm.ATTR_TOOL_ARGS]) == {"email": "[EMAIL]"}
    assert attrs[tm.ATTR_TOOL_OK] is True

    await lookup_result(q="x")
    attrs = _attrs(spans, f"{tm.SPAN_TOOL_PREFIX}lookup_result")
    assert attrs[tm.ATTR_TOOL_OK] is False and attrs[tm.ATTR_TOOL_ERROR] == "not_found"


async def test_traced_node_is_reexported(spans: InMemorySpanExporter) -> None:
    @traced_node("router")
    async def node(state: dict[str, Any]) -> dict[str, Any]:
        return {"intent": "faq", "confidence": 0.9}

    await node({})
    attrs = _attrs(spans, f"{tm.SPAN_NODE_PREFIX}router")
    assert attrs[tm.ATTR_NODE] == "router" and attrs[tm.ATTR_CONFIDENCE] == 0.9
