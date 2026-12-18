from __future__ import annotations

from collections.abc import AsyncIterator

import pytest

from agentops.channels.texts import OPERATOR_JOINED, OPERATOR_LEFT, REQUEST_DECLINED
from agentops.core.config import Settings
from agentops.core.types import (
    Channel,
    EscalationReason,
    EscalationStatus,
    Language,
    Message,
    Role,
    ToolCall,
    ToolResult,
)
from agentops.panel.actions import (
    OperatorService,
    default_result_renderer,
    load_result_renderer,
)
from agentops.panel.store import EscalationNotFoundError, EscalationStateError
from tests.api.fakes import FakeMemory, TestEnv, build_test_env, make_escalation


@pytest.fixture
async def env(settings: Settings) -> AsyncIterator[TestEnv]:
    e = await build_test_env(settings)
    yield e
    await e.container.aclose()


def _payment_call() -> ToolCall:
    return ToolCall(
        name="create_payment",
        args={"application_id": "APP-000001", "amount_kzt": 50000},
        requires_approval=True,
    )


async def test_approve_runs_pending_tools_and_delivers(env: TestEnv) -> None:
    await env.memory.append("web:abc", Message(role=Role.USER, content="Оплатите 50000 тг"))
    esc = make_escalation(reason=EscalationReason.APPROVAL_REQUIRED, pending=[_payment_call()])
    await env.store.submit(esc)

    out = await env.container.actions.approve(esc.id, "alice")

    (call,) = env.crm.calls
    assert call.name == "create_payment" and call.approved_by == "alice"
    assert not call.requires_approval
    assert out.escalation.status is EscalationStatus.APPROVED
    assert out.sent_text is not None and out.sent_text.startswith(esc.suggested_answer or "")
    assert len(out.sent_text.splitlines()) == 2  # draft + rendered tool result line
    assert out.example is not None and out.example.kind == "approved"
    assert out.example.context[-1].content == "Оплатите 50000 тг"

    msgs = await env.store.list_operator_messages("web:abc")
    assert [m.text for m in msgs] == [out.sent_text]
    assert msgs[0].operator == "alice"
    last = env.memory.messages["web:abc"][-1]
    assert last.role is Role.ASSISTANT and last.name == "operator"


async def test_approve_without_draft_but_with_tools(env: TestEnv) -> None:
    esc = make_escalation(suggested_answer=None, pending=[_payment_call()])
    await env.store.submit(esc)
    out = await env.container.actions.approve(esc.id, "alice")
    assert out.example is not None and out.example.operator_answer == "create_payment"


async def test_approve_nothing_to_send(env: TestEnv) -> None:
    esc = make_escalation(suggested_answer=None)
    await env.store.submit(esc)
    with pytest.raises(EscalationStateError):
        await env.container.actions.approve(esc.id, "alice")


async def test_edit_masks_memory_and_saves_example(env: TestEnv) -> None:
    esc = make_escalation()
    await env.store.submit(esc)
    out = await env.container.actions.edit(esc.id, "bob", "Позвоните нам: +77011234567")
    assert out.example is not None and out.example.kind == "edited"
    # training data may leave the system (fine-tuning): masked like memory
    assert out.example.operator_answer == "Позвоните нам: [PHONE]"
    # user receives the real text, memory only the masked one
    (msg,) = await env.store.list_operator_messages(esc.conversation_id)
    assert "+77011234567" in msg.text
    assert env.memory.messages[esc.conversation_id][-1].content == "Позвоните нам: [PHONE]"
    with pytest.raises(EscalationStateError):
        await env.container.actions.edit(esc.id, "bob", "again")


async def test_edit_rejects_empty(env: TestEnv) -> None:
    esc = make_escalation()
    await env.store.submit(esc)
    with pytest.raises(EscalationStateError):
        await env.container.actions.edit(esc.id, "bob", "  ")


async def test_take_over_reply_close_flow(env: TestEnv) -> None:
    esc = make_escalation(language=Language.KK)
    await env.store.submit(esc)
    actions = env.container.actions

    with pytest.raises(EscalationStateError):
        await actions.reply(esc.id, "alice", "too early")

    out = await actions.take_over(esc.id, "alice")
    assert out.sent_text == OPERATOR_JOINED[Language.KK]
    assert await env.store.active_handoff(esc.conversation_id) == esc.id

    await actions.reply(esc.id, "alice", "Сәлеметсіз бе!")
    with pytest.raises(EscalationStateError):
        await actions.reply(esc.id, "alice", " ")

    closed = await actions.close(esc.id, "alice")
    assert closed.sent_text == OPERATOR_LEFT[Language.KK]
    assert closed.escalation.status is EscalationStatus.CLOSED
    texts = [m.text for m in await env.store.list_operator_messages(esc.conversation_id)]
    assert texts == [OPERATOR_JOINED[Language.KK], "Сәлеметсіз бе!", OPERATOR_LEFT[Language.KK]]


async def test_close_pending_sends_nothing(env: TestEnv) -> None:
    esc = make_escalation()
    await env.store.submit(esc)
    out = await env.container.actions.close(esc.id, "alice")
    assert out.sent_text is None
    assert await env.store.list_operator_messages(esc.conversation_id) == []


async def test_telegram_delivery_goes_through_bot(env: TestEnv) -> None:
    esc = make_escalation("tg:555", channel=Channel.TELEGRAM)
    await env.store.submit(esc)
    await env.container.actions.approve(esc.id, "alice")
    assert env.bot.sent == [(555, esc.suggested_answer)]


async def test_missing_escalation(env: TestEnv) -> None:
    with pytest.raises(EscalationNotFoundError):
        await env.container.actions.approve("esc_nope", "alice")


async def test_pending_tools_without_crm_refused(env: TestEnv) -> None:
    actions = OperatorService(
        store=env.store, memory=FakeMemory(), messenger=env.container.messenger, crm=None
    )
    esc = make_escalation(pending=[_payment_call()])
    await env.store.submit(esc)
    with pytest.raises(EscalationStateError):
        await actions.approve(esc.id, "alice")
    got = await env.store.get(esc.id)
    assert got is not None and got.status is EscalationStatus.PENDING  # nothing changed


async def test_plain_protocol_messenger_and_summary_context(env: TestEnv) -> None:
    class PlainMessenger:
        def __init__(self) -> None:
            self.sent: list[str] = []

        async def send(self, *, conversation_id: str, channel: Channel, text: str) -> None:
            self.sent.append(text)

    messenger = PlainMessenger()
    memory = FakeMemory()
    memory.summaries["web:abc"] = "earlier talk"
    actions = OperatorService(store=env.store, memory=memory, messenger=messenger)
    esc = make_escalation()
    await env.store.submit(esc)
    out = await actions.approve(esc.id, "alice")
    assert messenger.sent == [esc.suggested_answer]
    assert out.example is not None
    assert out.example.context[0].content == "Conversation summary: earlier talk"


def test_default_renderer() -> None:
    ok = ToolResult(call_id="1", name="create_payment", ok=True)
    bad = ToolResult(call_id="1", name="create_payment", ok=False, error_code="conflict")
    assert default_result_renderer(ok, Language.RU) == "Выполнено: create_payment"
    assert "conflict" in default_result_renderer(bad, Language.EN)
    assert callable(load_result_renderer())


async def test_edit_never_runs_pending_tools(env: TestEnv) -> None:
    esc = make_escalation(pending=[_payment_call()])
    await env.store.submit(esc)
    out = await env.container.actions.edit(esc.id, "alice", "К сожалению, оплата недоступна.")
    assert out.tool_results == [] and env.crm.calls == []
    assert out.sent_text == "К сожалению, оплата недоступна."


async def test_reject_runs_nothing_and_notifies_user(env: TestEnv) -> None:
    esc = make_escalation(pending=[_payment_call()])
    await env.store.submit(esc)
    out = await env.container.actions.reject(esc.id, "alice")
    assert out.escalation.status is EscalationStatus.REJECTED
    assert out.sent_text == REQUEST_DECLINED[Language.RU]
    assert env.crm.calls == []
    with pytest.raises(EscalationStateError):  # answered: cannot approve afterwards
        await env.container.actions.approve(esc.id, "alice")
    assert env.crm.calls == []


async def test_approve_refuses_incomplete_pending_call(env: TestEnv) -> None:
    incomplete = ToolCall(
        name="create_payment", args={"application_id": "APP-000001"}, requires_approval=True
    )
    esc = make_escalation(pending=[incomplete])
    await env.store.submit(esc)
    with pytest.raises(EscalationStateError, match="incomplete"):
        await env.container.actions.approve(esc.id, "alice")
    got = await env.store.get(esc.id)
    assert got is not None and got.status is EscalationStatus.PENDING
    assert env.crm.calls == []


async def test_approve_signs_and_rechecks_policy(env: TestEnv) -> None:
    from agentops.core.approval import ApprovalSigner
    from agentops.guardrails.policy import DefaultActionPolicy

    signer = ApprovalSigner("k")
    actions = OperatorService(
        store=env.store,
        memory=FakeMemory(),
        messenger=env.container.messenger,
        crm=env.crm,
        signer=signer,
        policy=DefaultActionPolicy(signer=signer),
    )
    esc = make_escalation(pending=[_payment_call()])
    await env.store.submit(esc)
    await actions.approve(esc.id, "alice")
    (call,) = env.crm.calls
    assert signer.verify(call) and ApprovalSigner.operator_of(call.approved_by) == "alice"

    # an anonymous requester's dangerous record call is refused before anything runs
    anon = make_escalation(pending=[_payment_call()]).model_copy(update={"participant_id": None})
    await env.store.submit(anon)
    with pytest.raises(EscalationStateError, match="login_required"):
        await actions.approve(anon.id, "alice")
    assert len(env.crm.calls) == 1
