"""Template rendering of tool results (strings the data/eval agent relies on)."""

from __future__ import annotations

from typing import Any

import pytest

from agentops.agents import prompts
from agentops.agents.render import render_tool_result
from agentops.core.datasets import CRMSeed
from agentops.core.types import Language, ToolResult

KK, RU, EN = Language.KK, Language.RU, Language.EN


def ok(name: str, data: Any) -> ToolResult:
    return ToolResult(call_id="tc_1", name=name, ok=True, data=data)


def err(name: str, code: str) -> ToolResult:
    return ToolResult(call_id="tc_1", name=name, ok=False, error="x", error_code=code)


def test_application_status_ru_exact(mini_crm_seed: CRMSeed) -> None:
    app = mini_crm_seed.applications[0].model_dump(mode="json")
    text = render_tool_result(ok("get_application_status", app), RU)
    assert text == "Заявка APP-000001 (резидентство): на рассмотрении."


@pytest.mark.parametrize(
    ("lang", "label", "comment"),
    [
        (KK, "қосымша ақпарат қажет", "Түсініктеме: missing charter."),
        (RU, "нужны дополнительные сведения", "Комментарий: missing charter."),
        (EN, "more information needed", "Comment: missing charter."),
    ],
)
def test_needs_info_appends_comment(
    mini_crm_seed: CRMSeed, lang: Language, label: str, comment: str
) -> None:
    app = mini_crm_seed.applications[1].model_dump(mode="json")
    text = render_tool_result(ok("get_application_status", app), lang)
    assert "APP-000002" in text and label in text and text.endswith(comment)


def test_payments(mini_crm_seed: CRMSeed) -> None:
    items = [p.model_dump(mode="json") for p in mini_crm_seed.payments]
    text = render_tool_result(ok("check_payment_status", {"items": items}), EN)
    assert "PAY-000001" in text and "paid" in text
    assert "PAY-000002" in text and "pending" in text
    assert "50 000 ₸" in text
    empty = render_tool_result(ok("check_payment_status", {"items": []}), KK)
    assert empty == prompts.CLARIFY_NOT_FOUND[KK]


@pytest.mark.parametrize("lang", list(Language))
def test_booking_has_iso_date_and_time(mini_crm_seed: CRMSeed, lang: Language) -> None:
    slot = mini_crm_seed.slots[0].model_copy(update={"participant_id": "PRT-00001"})
    text = render_tool_result(ok("book_slot", slot.model_dump(mode="json")), lang)
    assert "2026-12-21" in text and "10:00" in text and "SLOT-0001" in text


def test_free_slots(mini_crm_seed: CRMSeed) -> None:
    free = [s.model_dump(mode="json") for s in mini_crm_seed.slots if s.is_free]
    text = render_tool_result(ok("list_free_slots", {"items": free}), RU)
    assert "SLOT-0001" in text and "SLOT-0003" in text and "15:00" in text
    none = render_tool_result(ok("list_free_slots", {"items": []}), EN)
    assert none == prompts.NO_FREE_SLOTS[EN]


def test_ticket_participants_and_payment_creation(mini_crm_seed: CRMSeed) -> None:
    ticket = {
        "id": "TCK-000007",
        "participant_id": None,
        "subject": "s",
        "description": "d",
        "category": "question",
        "priority": "normal",
        "status": "open",
        "conversation_id": None,
        "created_at": "2026-12-18T00:00:00Z",
    }
    assert "TCK-000007" in render_tool_result(ok("create_ticket", ticket), KK)
    people = [{"id": "PRT-00001", "full_name": "A B", "company": "C", "preferred_lang": "kk"}]
    found = render_tool_result(ok("search_participant", {"items": people}), EN)
    assert found == "Found: PRT-00001: A B (C)."
    nobody = render_tool_result(ok("search_participant", {"items": []}), RU)
    assert nobody == prompts.CLARIFY_NOT_FOUND[RU]
    pay = mini_crm_seed.payments[1].model_dump(mode="json")
    assert render_tool_result(ok("create_payment", pay), RU).startswith("Платёж создан.")
    app = {**mini_crm_seed.applications[0].model_dump(mode="json"), "status": "withdrawn"}
    assert "отозвана" in render_tool_result(ok("delete_application", app), RU)


@pytest.mark.parametrize(
    ("name", "code", "expected"),
    [
        ("get_application_status", "not_found", prompts.CLARIFY_NOT_FOUND),
        ("book_slot", "conflict", prompts.SLOT_CONFLICT),
        ("create_ticket", "conflict", prompts.CLARIFY_ARGS),
        ("create_payment", "approval_required", prompts.APPROVAL_PENDING),
        ("get_application_status", "denied", prompts.ACCESS_DENIED),
        ("get_application_status", "transport", prompts.ESCALATION_ACK),
        ("get_application_status", "invalid_args", prompts.CLARIFY_ARGS),
    ],
)
def test_errors(name: str, code: str, expected: dict[Language, str]) -> None:
    assert render_tool_result(err(name, code), EN) == expected[EN]


def test_unknown_tool_or_bad_payload_is_generic() -> None:
    assert render_tool_result(ok("mystery", {}), RU) == prompts.TOOL_DONE[RU]
    assert render_tool_result(ok("get_application_status", {"id": 1}), KK) == prompts.TOOL_DONE[KK]
    assert render_tool_result(ok("check_payment_status", "oops"), EN) == prompts.TOOL_DONE[EN]


def test_canned_texts_cover_every_language() -> None:
    tables = [v for k, v in vars(prompts).items() if k.isupper() and isinstance(v, dict)]
    assert len(tables) >= 14
    for table in tables:
        assert set(table) == set(Language)
        assert all(isinstance(t, str) and t for t in table.values())
