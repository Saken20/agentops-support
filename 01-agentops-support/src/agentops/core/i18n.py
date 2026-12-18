"""kk/ru/en labels for CRM values shared by the ops agent and the data generator.

The generator writes these exact strings into ``expected_answer_contains`` and the ops
agent must put them verbatim into its answers, so both sides import them from here.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping
from enum import StrEnum
from typing import Any

from agentops.core.domain import ApplicationStatus, PaymentStatus, Program
from agentops.core.types import Language

KK, RU, EN = Language.KK, Language.RU, Language.EN

APPLICATION_STATUS_LABELS: dict[ApplicationStatus, dict[Language, str]] = {
    ApplicationStatus.SUBMITTED: {KK: "жіберілді", RU: "подана", EN: "submitted"},
    ApplicationStatus.UNDER_REVIEW: {KK: "қаралуда", RU: "на рассмотрении", EN: "under review"},
    ApplicationStatus.NEEDS_INFO: {
        KK: "қосымша ақпарат қажет",
        RU: "нужны дополнительные сведения",
        EN: "more information needed",
    },
    ApplicationStatus.APPROVED: {KK: "мақұлданды", RU: "одобрена", EN: "approved"},
    ApplicationStatus.REJECTED: {KK: "қабылданбады", RU: "отклонена", EN: "rejected"},
    ApplicationStatus.WITHDRAWN: {KK: "кері қайтарылды", RU: "отозвана", EN: "withdrawn"},
}

PAYMENT_STATUS_LABELS: dict[PaymentStatus, dict[Language, str]] = {
    PaymentStatus.PENDING: {KK: "төлем күтілуде", RU: "ожидает оплаты", EN: "pending"},
    PaymentStatus.PAID: {KK: "төленді", RU: "оплачен", EN: "paid"},
    PaymentStatus.FAILED: {KK: "өтпеді", RU: "не прошёл", EN: "failed"},
    PaymentStatus.REFUNDED: {KK: "қайтарылды", RU: "возвращён", EN: "refunded"},
}

PROGRAM_LABELS: dict[Program, dict[Language, str]] = {
    Program.RESIDENCY: {KK: "резиденттік", RU: "резидентство", EN: "residency"},
    Program.ACCELERATOR: {KK: "акселератор", RU: "акселератор", EN: "accelerator"},
    Program.GRANT: {KK: "грант", RU: "грант", EN: "grant"},
    Program.COWORKING: {KK: "коворкинг", RU: "коворкинг", EN: "coworking"},
}

_TABLES: dict[type[StrEnum], Mapping[Any, dict[Language, str]]] = {
    ApplicationStatus: APPLICATION_STATUS_LABELS,
    PaymentStatus: PAYMENT_STATUS_LABELS,
    Program: PROGRAM_LABELS,
}


def label(value: StrEnum, lang: Language) -> str:
    """Localized label for an ApplicationStatus / PaymentStatus / Program value."""
    return _TABLES[type(value)][value][lang]


def format_date(value: dt.date) -> str:
    """Dates in answers are ISO ``YYYY-MM-DD`` in every language (evals match on it)."""
    return value.isoformat()


def format_time(value: dt.time) -> str:
    """Times in answers are ``HH:MM`` (evals match on it)."""
    return value.strftime("%H:%M")


def format_amount(amount_kzt: int) -> str:
    """``50000`` -> ``"50 000 ₸"`` (not used in expected_answer_contains: statuses are)."""
    return f"{amount_kzt:,}".replace(",", " ") + " ₸"
