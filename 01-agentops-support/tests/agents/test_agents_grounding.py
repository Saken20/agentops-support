"""Router strong prior and dialog-grounded tool args (fresh phrasings, not eval items)."""

from __future__ import annotations

from typing import Any

import pytest

from agentops.agents.keywords import is_howto, strong_intent, wants_booking
from agentops.agents.nodes import ground_args
from agentops.core.tools import ToolName
from agentops.core.types import ConversationState, Intent, Message, Role


@pytest.mark.parametrize(
    ("text", "context", "expected"),
    [
        ("Что там по APP-004242?", "", Intent.APPLICATION_STATUS),
        ("Please cancel and withdraw APP-004242", "", Intent.APPLICATION_STATUS),
        ("Оплатите 9000 тенге за APP-004242", "", Intent.PAYMENT_STATUS),
        ("PAY-001234 қандай күйде?", "", Intent.PAYMENT_STATUS),
        ("SLOT-0042 подойдёт", "", Intent.BOOK_SLOT),
        ("Есть новости по моей заявке?", "", Intent.APPLICATION_STATUS),
        ("Did my payment go through?", "", Intent.PAYMENT_STATUS),
        ("Менің өтінімім не болды?", "", Intent.APPLICATION_STATUS),
        ("А статус какой?", "user: заявка APP-000777", Intent.APPLICATION_STATUS),
        ("А статус какой?", "", None),
        ("How do I pay the membership fee?", "", None),  # general how-to stays FAQ
        ("Какие документы нужны для резидентства?", "", None),
    ],
)
def test_strong_intent(text: str, context: str, expected: Intent | None) -> None:
    assert strong_intent(text, context) is expected


def _state(text: str, *history: tuple[Role, str]) -> ConversationState:
    return {
        "masked_text": text,
        "history": [Message(role=r, content=c) for r, c in history],
        "summary": None,
    }


def _ground(tool: ToolName, state: ConversationState, **args: Any) -> dict[str, Any]:
    ground_args(state, tool, args)
    return args


def test_ground_application_id_from_followup_turn() -> None:
    st = _state("А по ней что?", (Role.USER, "Заявка APP-000777"), (Role.ASSISTANT, "ok"))
    assert _ground(ToolName.GET_APPLICATION_STATUS, st) == {"application_id": "APP-000777"}
    # an id the model already chose is kept
    st2 = _state("APP-000111 и APP-000222")
    got = _ground(ToolName.GET_APPLICATION_STATUS, st2, application_id="APP-000111")
    assert got == {"application_id": "APP-000111"}


def test_ground_payment_key_prefers_newest_id_kind() -> None:
    st = _state("Has it been paid?", (Role.USER, "my application APP-000777"))
    assert _ground(ToolName.CHECK_PAYMENT_STATUS, st) == {"application_id": "APP-000777"}
    st2 = _state("and PAY-000555?", (Role.USER, "my application APP-000777"))
    assert _ground(ToolName.CHECK_PAYMENT_STATUS, st2) == {"payment_id": "PAY-000555"}
    assert _ground(ToolName.CHECK_PAYMENT_STATUS, _state("did my payment arrive?")) == {}


def test_ground_dangerous_amount_and_booking_date() -> None:
    st = _state("Переведите 12 500 тенге за APP-000321")
    assert _ground(ToolName.CREATE_PAYMENT, st) == {
        "application_id": "APP-000321",
        "amount_kzt": 12500,
    }
    book = _state("Да, запишите", (Role.USER, "Можно на 2027-02-03 в 15:00?"))
    assert _ground(ToolName.BOOK_SLOT, book) == {"date": "2027-02-03", "time": "15:00"}
    assert _ground(ToolName.BOOK_SLOT, _state("хочу SLOT-0099")) == {"slot_id": "SLOT-0099"}
    # dates from assistant messages (e.g. a list of free slots) are not the user's choice
    offer = _state("запишите", (Role.ASSISTANT, "Свободно: 2027-02-03 09:00"))
    assert _ground(ToolName.BOOK_SLOT, offer) == {}


@pytest.mark.parametrize(
    ("text", "howto", "booking"),
    [
        ("Как вернуть деньги за оплату?", True, False),
        ("How can I reschedule a consultation?", True, False),
        ("Кеңесті қалай ауыстыруға болады?", True, False),
        ("Как там APP-000777?", False, False),
        ("Можно на 2027-02-03 в 15:00?", False, True),
        ("Book me for 2027-02-03, any time", False, True),
        ("Какие слоты свободны 2027-02-03?", False, False),
        ("SLOT-0042 подойдёт", False, True),
        ("Хочу записаться на консультацию", False, False),
    ],
)
def test_howto_and_booking_detectors(text: str, howto: bool, booking: bool) -> None:
    assert is_howto(text) is howto
    assert wants_booking(text) is booking


def test_slot_named_now_overrides_model_date() -> None:
    st = _state("Хочу SLOT-0143")
    got = _ground(ToolName.BOOK_SLOT, st, date="2026-12-18", time="11:00")
    assert got == {"slot_id": "SLOT-0143"}
