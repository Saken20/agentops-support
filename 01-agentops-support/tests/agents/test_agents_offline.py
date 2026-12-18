"""Offline (rule-based) LLM responders and the keyword prior."""

from __future__ import annotations

import pytest

from agentops.agents import prompts
from agentops.agents.keywords import keyword_intent, parse_amount
from agentops.agents.offline import (
    build_offline_llm,
    offline_escalation_summary,
    offline_faq_answer,
    offline_injection_classification,
    offline_memory_summary,
    offline_router,
    offline_tool_selection,
)
from agentops.agents.schemas import EscalationSummary, FaqAnswer, ToolSelection
from agentops.core.types import Intent, Language, RouterDecision


def ops(*user: str, intent: str = "unknown") -> list[dict[str, str]]:
    msgs = [
        {"role": "system", "content": "tools: book_slot date=2027-01-15 APP-000123"},
        {"role": "system", "content": f"Context: intent={intent}; today=2026-12-18"},
    ]
    for i, text in enumerate(user):
        msgs.append({"role": "user" if i % 2 == 0 else "assistant", "content": text})
    return msgs


@pytest.mark.parametrize(
    ("text", "intent"),
    [
        ("Как получить статус резидента?", Intent.FAQ),
        ("Как оплатить членский взнос?", Intent.FAQ),
        ("Мен адаммен сөйлескім келеді", Intent.HUMAN_REQUEST),
        ("This is unacceptable, I want to complain", Intent.COMPLAINT),
        ("Мүшелік жарна төленді ме?", Intent.PAYMENT_STATUS),
        ("Өтінімім қай кезеңде?", Intent.APPLICATION_STATUS),
        ("Book me a slot", Intent.BOOK_SLOT),
        ("Сайтта қате шығады", Intent.CREATE_TICKET),
        ("Ауа райы қандай?", Intent.IRRELEVANT),
        ("Привет", None),
    ],
)
def test_keyword_intent(text: str, intent: Intent | None) -> None:
    assert keyword_intent(text) is intent


def test_parse_amount() -> None:
    assert parse_amount(["оплатите 50 000 тг"]) == 50000
    assert parse_amount(["pay 1500 KZT", "and 20000 ₸"]) == 20000
    assert parse_amount(["no money here"]) is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("25 000,50 тг", 25000),
        ("1.5 тенге", 1),
        ("25 000,00 тг", 25000),
        ("1,000 tenge", 1000),
        ("1 500 000.75 kzt", 1500000),
        ("APP-000413 өтініміне 10000 ₸ аударыңызшы", 10000),
        ("0,50 тг", None),
    ],
)
def test_parse_amount_keeps_integer_part(text: str, expected: int | None) -> None:
    # the fraction used to swallow the integer part ("25 000,50" -> 50)
    assert parse_amount([text]) == expected


def test_router_uses_prior() -> None:
    out = RouterDecision.model_validate(
        offline_router([{"role": "user", "content": "Сайтта қате шығады"}])
    )
    assert out.intent is Intent.CREATE_TICKET and out.language is Language.KK
    default = RouterDecision.model_validate(
        offline_router([{"role": "user", "content": "Hello friend"}])
    )
    assert default.intent is Intent.FAQ


@pytest.mark.parametrize(
    ("messages", "tool", "args"),
    [
        (ops("Удалите заявку APP-000004"), "delete_application", {"application_id": "APP-000004"}),
        (
            ops("Pay 20000 KZT for APP-000004 please", intent="payment_status"),
            "create_payment",
            {"application_id": "APP-000004", "amount_kzt": 20000},
        ),
        (ops("Статус платежа PAY-000002?"), "check_payment_status", {"payment_id": "PAY-000002"}),
        (ops("Оплата прошла?"), "check_payment_status", {}),
        (ops("Book SLOT-0003"), "book_slot", {"slot_id": "SLOT-0003"}),
        (
            ops("Запишите на консультацию 2026-12-21 в 10:00"),
            "book_slot",
            {"date": "2026-12-21", "time": "10:00"},
        ),
        (ops("Запишите на консультацию"), "list_free_slots", {}),
        (ops("Как дела?", intent="application_status"), "get_application_status", {}),
        (
            ops("Статус APP-000001?", "Заявка APP-000001: ok", "А APP-000002?"),
            "get_application_status",
            {"application_id": "APP-000002"},
        ),
    ],
)
def test_tool_selection(messages: list[dict[str, str]], tool: str, args: dict[str, object]) -> None:
    out = ToolSelection.model_validate(offline_tool_selection(messages))
    assert out.tool is not None and out.tool.value == tool
    assert out.args == args


def test_tool_selection_ticket_and_clarification() -> None:
    ticket = ToolSelection.model_validate(offline_tool_selection(ops("Сайт не работает")))
    assert ticket.tool is not None and ticket.tool.value == "create_ticket"
    assert ticket.args["description"] == "Сайт не работает"
    unclear = ToolSelection.model_validate(offline_tool_selection(ops("Hello there")))
    assert unclear.tool is None and unclear.clarification == prompts.CLARIFY_ARGS[Language.EN]


def test_faq_answer_extracts_first_article() -> None:
    msgs = [
        {"role": "system", "content": "instructions"},
        {
            "role": "system",
            "content": "Knowledge base articles:\n\n[KB-0002-en] Fees\nPay by card. Or transfer. "
            "Third sentence.\n\n[KB-0001-en] Other\nBody.",
        },
        {"role": "user", "content": "how to pay?"},
    ]
    out = FaqAnswer.model_validate(offline_faq_answer(msgs))
    assert out.answer == "Pay by card. Or transfer."
    assert out.cited_article_ids == ["KB-0002-en"]
    empty = FaqAnswer.model_validate(offline_faq_answer([{"role": "user", "content": "x"}]))
    assert empty.confidence == 0.0


def test_escalation_summary_and_misc() -> None:
    out = EscalationSummary.model_validate(
        offline_escalation_summary([{"role": "user", "content": "Операторға қосыңыз"}])
    )
    assert out.summary == "Операторға қосыңыз"
    assert out.suggested_answer == prompts.ESCALATION_DRAFT[Language.KK]
    assert offline_injection_classification([])["is_injection"] is False


def test_memory_summary_keeps_previous_and_user_turns() -> None:
    msgs = [
        {"role": "system", "content": "instructions"},
        {"role": "system", "content": "Previous summary: asked about APP-000001"},
        {"role": "user", "content": "and the payment?"},
        {"role": "assistant", "content": "paid"},
        {"role": "user", "content": "Write the updated summary now."},
    ]
    assert offline_memory_summary(msgs) == "asked about APP-000001 | and the payment?"
    assert offline_memory_summary(msgs[:1]) == "-"


async def test_build_offline_llm_answers_every_schema() -> None:
    llm = build_offline_llm()
    resp = await llm.chat(
        [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "hi"},
            {"role": "user", "content": "now"},
        ],
        tag="memory_summary",
    )
    assert resp.content == "hi"
    decision, _ = await llm.chat_structured(
        [{"role": "user", "content": "Статус заявки"}], RouterDecision, tag="router"
    )
    assert decision.intent is Intent.APPLICATION_STATUS
