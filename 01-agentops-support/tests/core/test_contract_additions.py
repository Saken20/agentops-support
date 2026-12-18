from __future__ import annotations

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import ValidationError

from agentops.core import telemetry as tm
from agentops.core.domain import ApplicationStatus, ParticipantPublic, PaymentStatus, Program
from agentops.core.i18n import format_amount, format_date, format_time, label
from agentops.core.tools import (
    EVAL_KEY_ARGS,
    IDENTITY_ARG_TOOLS,
    TOOL_ARGS,
    BookSlotArgs,
    CheckPaymentStatusArgs,
    GetApplicationStatusArgs,
    ToolErrorCode,
    split_tool_error,
)
from agentops.core.types import Intent, Language, Route


def test_exactly_one_lookup_key() -> None:
    GetApplicationStatusArgs(application_id="APP-000001")
    GetApplicationStatusArgs(participant_id="PRT-00001")
    with pytest.raises(ValidationError):
        GetApplicationStatusArgs()
    with pytest.raises(ValidationError):
        GetApplicationStatusArgs(application_id="APP-000001", participant_id="PRT-00001")
    CheckPaymentStatusArgs(participant_id="PRT-00001")
    with pytest.raises(ValidationError):
        CheckPaymentStatusArgs(payment_id="PAY-000001", application_id="APP-000001")


def test_book_slot_needs_slot_or_date() -> None:
    BookSlotArgs(participant_id="PRT-00001", slot_id="SLOT-0001")
    with pytest.raises(ValidationError):
        BookSlotArgs(participant_id="PRT-00001")


def test_eval_keys_are_real_fields() -> None:
    for tool, keys in EVAL_KEY_ARGS.items():
        assert set(keys) <= set(TOOL_ARGS[tool].model_fields), tool
    for tool in IDENTITY_ARG_TOOLS:
        assert "participant_id" in TOOL_ARGS[tool].model_fields


def test_split_tool_error() -> None:
    assert split_tool_error("not_found: APP-000999") == ("not_found", "APP-000999")
    assert split_tool_error("boom") == (ToolErrorCode.INTERNAL.value, "boom")


def test_i18n_tables_complete() -> None:
    for enum in (ApplicationStatus, PaymentStatus, Program):
        for value in enum:
            for lang in Language:
                assert label(value, lang)
    assert label(ApplicationStatus.UNDER_REVIEW, Language.RU) == "на рассмотрении"
    import datetime as dt

    assert format_date(dt.date(2026, 12, 21)) == "2026-12-21"
    assert format_time(dt.time(9, 0)) == "09:00"
    assert format_amount(50000) == "50 000 ₸"


def test_participant_public_has_no_pii() -> None:
    assert set(ParticipantPublic.model_fields) == {"id", "full_name", "company", "preferred_lang"}


async def test_traced_node_records_result_attributes() -> None:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    @tm.traced_node("router", tracer=provider.get_tracer("t"))
    async def node(state: dict[str, object]) -> dict[str, object]:
        return {"intent": Intent.FAQ, "route": Route.FAQ_AGENT, "confidence": 0.8}

    assert await node({}) == {"intent": Intent.FAQ, "route": Route.FAQ_AGENT, "confidence": 0.8}
    (span,) = exporter.get_finished_spans()
    assert span.name == "agent.node.router"
    attrs = dict(span.attributes or {})
    assert attrs[tm.ATTR_INTENT] == "faq"
    assert attrs[tm.ATTR_ROUTE] == "faq_agent"
    assert attrs[tm.ATTR_CONFIDENCE] == 0.8


async def test_traced_node_marks_errors() -> None:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    @tm.traced_node("ops_agent", tracer=provider.get_tracer("t"))
    async def node(state: dict[str, object]) -> dict[str, object]:
        raise RuntimeError("x")

    with pytest.raises(RuntimeError):
        await node({})
    (span,) = exporter.get_finished_spans()
    assert not span.status.is_ok
