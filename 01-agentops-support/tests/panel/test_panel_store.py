from __future__ import annotations

import json
from collections.abc import AsyncIterator
from datetime import timedelta

import pytest

from agentops.api.container import open_panel_store
from agentops.core.config import Settings
from agentops.core.protocols import EscalationSink
from agentops.core.types import Channel, EscalationStatus, ToolCall
from agentops.panel.schemas import ContextMessage
from agentops.panel.store import EscalationNotFoundError, EscalationStateError, EscalationStore
from tests.api.fakes import make_escalation


@pytest.fixture
async def store(settings: Settings) -> AsyncIterator[EscalationStore]:
    engine, s = await open_panel_store(settings.database_url, settings.training_examples_path)
    yield s
    await engine.dispose()


async def test_is_escalation_sink(store: EscalationStore) -> None:
    assert isinstance(store, EscalationSink)


async def test_submit_get_roundtrip(store: EscalationStore) -> None:
    call = ToolCall(name="create_payment", args={"application_id": "APP-000001", "amount_kzt": 5})
    esc = make_escalation(pending=[call])
    assert await store.submit(esc) == esc.id
    got = await store.get(esc.id)
    assert got is not None
    assert got.model_dump() == esc.model_dump()  # incl. tz-aware created_at and tool calls
    assert got.created_at.tzinfo is not None
    assert await store.get("esc_missing") is None


async def test_list_filters_and_counts(store: EscalationStore) -> None:
    a, b, c = make_escalation("c:a"), make_escalation("c:b"), make_escalation("c:c")
    for esc in (a, b, c):
        await store.submit(esc)
    await store.take_over(b.id, "op")
    await store.close(c.id)

    assert [e.id for e in await store.list()] == [a.id]
    assert {e.id for e in await store.list(None)} == {a.id, b.id, c.id}
    open_ids = {
        e.id
        for e in await store.list_statuses([EscalationStatus.PENDING, EscalationStatus.TAKEN_OVER])
    }
    assert open_ids == {a.id, b.id}
    counts = await store.counts()
    assert counts[EscalationStatus.PENDING] == 1
    assert counts[EscalationStatus.TAKEN_OVER] == 1
    assert counts[EscalationStatus.CLOSED] == 1
    assert counts[EscalationStatus.EDITED] == 0


async def test_active_handoff_lifecycle(store: EscalationStore) -> None:
    esc = make_escalation("web:x")
    await store.submit(esc)
    assert await store.active_handoff("web:x") is None
    taken = await store.take_over(esc.id, "alice")
    assert taken.status is EscalationStatus.TAKEN_OVER
    assert await store.get_operator(esc.id) == "alice"
    assert await store.active_handoff("web:x") == esc.id
    assert await store.active_handoff("web:other") is None
    await store.close(esc.id)
    assert await store.active_handoff("web:x") is None


async def test_approve_saves_positive_example(store: EscalationStore, settings: Settings) -> None:
    esc = make_escalation()
    await store.submit(esc)
    ex = await store.approve(esc.id, "bob", context=[{"role": "user", "content": "Ужасный сервис"}])
    assert ex.kind == "approved"
    assert ex.operator_answer == esc.suggested_answer == ex.agent_draft
    assert ex.context[0].role == "system" and esc.summary in ex.context[0].content
    assert ex.context[1] == ContextMessage(role="user", content="Ужасный сервис")
    got = await store.get(esc.id)
    assert got is not None and got.status is EscalationStatus.APPROVED

    lines = settings.training_examples_path.read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[0])["kind"] == "approved"
    assert [e.id for e in await store.list_training_examples("approved")] == [ex.id]


async def test_edit_saves_correction_pair(store: EscalationStore, settings: Settings) -> None:
    esc = make_escalation()
    await store.submit(esc)
    ex = await store.edit(esc.id, "bob", "Исправленный ответ")
    assert ex.kind == "edited"
    assert ex.agent_draft == esc.suggested_answer
    assert ex.operator_answer == "Исправленный ответ"
    assert ex.user_message == esc.user_message

    row = json.loads(settings.training_examples_path.read_text(encoding="utf-8"))
    assert row["operator_answer"] == "Исправленный ответ"
    assert row["escalation_id"] == esc.id
    (db_ex,) = await store.list_training_examples("edited")
    assert db_ex.model_dump() == ex.model_dump()
    assert await store.list_training_examples("approved") == []


async def test_invalid_transitions(store: EscalationStore) -> None:
    esc = make_escalation(suggested_answer=None)
    await store.submit(esc)
    with pytest.raises(EscalationStateError):
        await store.approve(esc.id, "op")  # no draft
    with pytest.raises(EscalationStateError):
        await store.edit(esc.id, "op", "   ")
    await store.edit(esc.id, "op", "fixed")
    with pytest.raises(EscalationStateError):
        await store.edit(esc.id, "op", "again")  # already answered
    with pytest.raises(EscalationStateError):
        await store.take_over(esc.id, "op")
    closed = await store.close(esc.id)
    assert closed.status is EscalationStatus.CLOSED
    assert (await store.close(esc.id)).status is EscalationStatus.CLOSED  # idempotent


async def test_missing_escalation_raises(store: EscalationStore) -> None:
    with pytest.raises(EscalationNotFoundError):
        await store.take_over("nope", "op")
    with pytest.raises(EscalationNotFoundError):
        await store.approve("nope", "op")


async def test_operator_messages_poll(store: EscalationStore) -> None:
    first = await store.add_operator_message("web:p", Channel.WEB, "hello", "alice")
    second = await store.add_operator_message("web:p", Channel.WEB, "second")
    await store.add_operator_message("web:other", Channel.WEB, "not mine")

    all_msgs = await store.list_operator_messages("web:p")
    assert [m.text for m in all_msgs] == ["hello", "second"]
    assert all_msgs[0].operator == "alice" and all_msgs[0].id == first.id
    after = await store.list_operator_messages("web:p", after=first.created_at)
    assert [m.id for m in after] == [second.id]
    assert await store.list_operator_messages("web:p", after=second.created_at) == []
    naive = (first.created_at - timedelta(seconds=1)).replace(tzinfo=None)
    assert len(await store.list_operator_messages("web:p", after=naive)) == 2
