"""Template rendering of CRM tool results into kk/ru/en answers.

Ops answers are rendered from tool data, not generated, so status labels, ids, dates and
times are always faithful (evals match on the ``core.i18n`` labels verbatim).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pydantic import ValidationError

from agentops.agents import prompts
from agentops.core.domain import Application, ParticipantPublic, Payment, Slot, Ticket
from agentops.core.i18n import format_amount, format_date, format_time, label
from agentops.core.tools import ToolErrorCode, ToolName
from agentops.core.types import Language, ToolResult

KK, RU, EN = Language.KK, Language.RU, Language.EN


def _application(app: Application, lang: Language) -> str:
    status = label(app.status, lang)
    program = label(app.program, lang)
    text = {
        KK: f"{app.id} өтінімі ({program}): {status}.",
        RU: f"Заявка {app.id} ({program}): {status}.",
        EN: f"Application {app.id} ({program}): {status}.",
    }[lang]
    if app.status_comment:
        prefix = {KK: "Түсініктеме", RU: "Комментарий", EN: "Comment"}[lang]
        text += f" {prefix}: {app.status_comment}."
    return text


def _payment(pay: Payment, lang: Language) -> str:
    status = label(pay.status, lang)
    amount = format_amount(pay.amount_kzt)
    return {
        KK: f"{pay.id} төлемі ({pay.application_id}, {amount}): {status}.",
        RU: f"Платёж {pay.id} ({pay.application_id}, {amount}): {status}.",
        EN: f"Payment {pay.id} ({pay.application_id}, {amount}): {status}.",
    }[lang]


def _slot_line(slot: Slot) -> str:
    return f"{format_date(slot.date)} {format_time(slot.time)} ({slot.id}, {slot.consultant})"


def _render_status(data: Any, lang: Language) -> str:
    return _application(Application.model_validate(data), lang)


def _render_payments(data: Any, lang: Language) -> str:
    items = [Payment.model_validate(p) for p in (data or {}).get("items", [])]
    if not items:
        return prompts.CLARIFY_NOT_FOUND[lang]
    return " ".join(_payment(p, lang) for p in items)


def _render_ticket(data: Any, lang: Language) -> str:
    ticket = Ticket.model_validate(data)
    return {
        KK: f"{ticket.id} өтініші тіркелді. Жақын арада жауап береміз.",
        RU: f"Обращение {ticket.id} создано. Мы ответим в ближайшее время.",
        EN: f"Ticket {ticket.id} has been created. We will get back to you soon.",
    }[lang]


def _render_booking(data: Any, lang: Language) -> str:
    slot = Slot.model_validate(data)
    d, t = format_date(slot.date), format_time(slot.time)
    return {
        KK: f"Сіз {d} күні {t} кеңеске жазылдыңыз ({slot.id}, {slot.consultant}).",
        RU: f"Вы записаны на консультацию {d} в {t} ({slot.id}, {slot.consultant}).",
        EN: f"You are booked for a consultation on {d} at {t} ({slot.id}, {slot.consultant}).",
    }[lang]


def _render_free_slots(data: Any, lang: Language) -> str:
    slots = [Slot.model_validate(s) for s in (data or {}).get("items", [])]
    if not slots:
        return prompts.NO_FREE_SLOTS[lang]
    lines = "; ".join(_slot_line(s) for s in slots)
    return {
        KK: f"Бос уақыттар: {lines}. Қай уақыт ыңғайлы екенін жазыңыз.",
        RU: f"Свободные слоты: {lines}. Напишите, какой вам подходит.",
        EN: f"Free slots: {lines}. Tell me which one suits you.",
    }[lang]


def _render_participants(data: Any, lang: Language) -> str:
    people = [ParticipantPublic.model_validate(p) for p in (data or {}).get("items", [])]
    if not people:
        return prompts.CLARIFY_NOT_FOUND[lang]
    lines = "; ".join(f"{p.id}: {p.full_name} ({p.company})" for p in people)
    return {KK: f"Табылды: {lines}.", RU: f"Найдено: {lines}.", EN: f"Found: {lines}."}[lang]


def _render_new_payment(data: Any, lang: Language) -> str:
    pay = Payment.model_validate(data)
    return {
        KK: f"Төлем құрылды. {_payment(pay, lang)}",
        RU: f"Платёж создан. {_payment(pay, lang)}",
        EN: f"Payment created. {_payment(pay, lang)}",
    }[lang]


_RENDERERS: dict[str, Callable[[Any, Language], str]] = {
    ToolName.GET_APPLICATION_STATUS.value: _render_status,
    ToolName.DELETE_APPLICATION.value: _render_status,
    ToolName.CHECK_PAYMENT_STATUS.value: _render_payments,
    ToolName.CREATE_TICKET.value: _render_ticket,
    ToolName.BOOK_SLOT.value: _render_booking,
    ToolName.LIST_FREE_SLOTS.value: _render_free_slots,
    ToolName.SEARCH_PARTICIPANT.value: _render_participants,
    ToolName.CREATE_PAYMENT.value: _render_new_payment,
}


def render_tool_error(result: ToolResult, lang: Language) -> str:
    """Localized clarification for a failed tool call (business errors only)."""
    code = result.error_code
    if code == ToolErrorCode.NOT_FOUND:
        return prompts.CLARIFY_NOT_FOUND[lang]
    if code == ToolErrorCode.CONFLICT:
        return (
            prompts.SLOT_CONFLICT[lang]
            if result.name == ToolName.BOOK_SLOT
            else prompts.CLARIFY_ARGS[lang]
        )
    if code == ToolErrorCode.APPROVAL_REQUIRED:
        return prompts.APPROVAL_PENDING[lang]
    if code == ToolErrorCode.DENIED:
        login = "login required" in (result.error or "")
        return prompts.CLARIFY_LOGIN[lang] if login else prompts.ACCESS_DENIED[lang]
    if code in (ToolErrorCode.TRANSPORT, ToolErrorCode.INTERNAL):
        return prompts.ESCALATION_ACK[lang]
    return prompts.CLARIFY_ARGS[lang]


def render_tool_result(result: ToolResult, lang: Language) -> str:
    """User-facing answer for ``result`` in ``lang`` (errors -> localized clarification)."""
    if not result.ok:
        return render_tool_error(result, lang)
    renderer = _RENDERERS.get(result.name)
    if renderer is None:
        return prompts.TOOL_DONE[lang]
    try:
        return renderer(result.data, lang)
    except (ValidationError, TypeError, AttributeError, KeyError):
        # unexpected payload shape: say it ran rather than show raw data
        return prompts.TOOL_DONE[lang]
