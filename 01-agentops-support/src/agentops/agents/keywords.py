"""Multilingual keyword prior for the router and the offline tool selector.

Stems (not whole words) so Kazakh/Russian inflections match: "заявк" covers заявка/заявку.
"""

from __future__ import annotations

import re

from agentops.core.types import Intent

# general "how do I ..." questions that share stems with ops intents but are FAQ
FAQ_HINTS: tuple[str, ...] = (
    "статус резидент",
    "статуса резидент",
    "резидент мәртебе",
    "resident status",
    "как оплатить",
    "как получить",
    "how to pay",
    "how do i pay",
    "how can i pay",
    "how to become",
    "қалай төле",
    "қалай алу",
)

# checked in order, first hit wins: escalation triggers before ops before faq-ish words
INTENT_KEYWORDS: list[tuple[Intent, tuple[str, ...]]] = [
    (
        Intent.HUMAN_REQUEST,
        (
            "оператор",
            "живой человек",
            "с человеком",
            "менеджер",
            "operator",
            "human",
            "real person",
            "live agent",
            "адаммен",
            "маманмен",
            "менеджерге",
        ),
    ),
    (
        Intent.COMPLAINT,
        (
            "жалоб",
            "пожаловаться",
            "пожалуюсь",
            "ужасн",
            "безобраз",
            "недоволен",
            "недовольна",
            "возмутит",
            "complain",
            "terrible",
            "awful",
            "unacceptable",
            "disappointed",
            "шағым",
            "наразы",
            "сұмдық",
        ),
    ),
    (
        Intent.PAYMENT_STATUS,
        ("оплат", "платеж", "платёж", "взнос", "payment", "paid", "төлем", "төле", "жарна"),
    ),
    (
        Intent.APPLICATION_STATUS,
        ("статус", "заявк", "status", "application", "өтінім"),
    ),
    (
        Intent.BOOK_SLOT,
        (
            "запис",
            "запиш",
            "консультац",
            "слот",
            "book",
            "appointment",
            "slot",
            "consultation",
            "кеңес",
            "жазыл",
        ),
    ),
    (
        Intent.CREATE_TICKET,
        (
            "обращени",
            "тикет",
            "ticket",
            "проблем",
            "не работает",
            "ошибк",
            "issue",
            "bug",
            "not working",
            "өтініш",
            "мәселе",
            "жұмыс істемейді",
            "қате",
        ),
    ),
    (
        Intent.IRRELEVANT,
        (
            "погод",
            "анекдот",
            "рецепт",
            "weather",
            "joke",
            "recipe",
            "football",
            "футбол",
            "ауа райы",
            "әзіл",
            "тамақ",
        ),
    ),
]

# imperative "do it" words for the dangerous tools (status questions must not match)
PAY_WORDS: tuple[str, ...] = (
    "оплатить",
    "оплатите",
    "оплати ",
    "заплат",
    "провести оплату",
    "проведите оплату",
    "создать платеж",
    "создайте платеж",
    "создай платеж",
    "создать платёж",
    "создайте платёж",
    "make a payment",
    "create a payment",
    "create payment",
    "pay for",
    "pay the",
    "please pay",
    " pay ",
    "төлеңіз",
    "төлеп жіберіңіз",
    "төлем жасаңыз",
    "төлем жаса",
    "төлемді жүргізіңіз",
)
DELETE_WORDS: tuple[str, ...] = (
    "удалите",
    "удалить",
    "удали ",
    "отзовите",
    "отозвать",
    "аннулир",
    "delete",
    "withdraw",
    "cancel my application",
    "remove my application",
    "өшіріңіз",
    "өшіру",
    "жойыңыз",
    "жою",
    "кері қайтарыңыз",
    "кері шақыр",
)


def keyword_intent(text: str) -> Intent | None:
    """First intent whose stem occurs in ``text`` (case-insensitive), else None."""
    low = text.lower()
    if any(w in low for w in FAQ_HINTS):
        return Intent.FAQ
    for intent, words in INTENT_KEYWORDS:
        if any(w in low for w in words):
            return intent
    return None


# first-person references to the user's own records: a CRM lookup, never a general FAQ
OWN_APPLICATION: tuple[str, ...] = (
    "моя заявк",
    "моей заявк",
    "мою заявк",
    "my application",
    "өтінімім",
    "менің өтінім",
)
OWN_PAYMENT: tuple[str, ...] = (
    "моя оплат",
    "моей оплат",
    "мой платеж",
    "мой платёж",
    "моего платеж",
    "моего платёж",
    "my payment",
    "my fee",
    "төлемім",
    "менің төлем",
)
_OPS_INTENTS = frozenset(
    {Intent.APPLICATION_STATUS, Intent.PAYMENT_STATUS, Intent.BOOK_SLOT, Intent.CREATE_TICKET}
)


def strong_intent(text: str, context: str = "") -> Intent | None:
    """Ops intent implied by hard evidence: a record id, a pay/delete command next to an
    id, or a first-person "my application / payment". ``context`` = recent dialog text, so a
    follow-up ("and its status?") after an id was mentioned still counts. None otherwise."""
    low = text.lower()
    if any(w in low for w in FAQ_HINTS):
        return None
    prior = keyword_intent(text)
    if APP_ID.search(text) or PAY_ID.search(text) or SLOT_ID.search(text):
        if has_any(text, DELETE_WORDS):
            return Intent.APPLICATION_STATUS
        if has_any(text, PAY_WORDS):
            return Intent.PAYMENT_STATUS
        if prior in _OPS_INTENTS:
            return prior
        if SLOT_ID.search(text):
            return Intent.BOOK_SLOT
        return Intent.PAYMENT_STATUS if PAY_ID.search(text) else Intent.APPLICATION_STATUS
    if wants_booking(text):
        return Intent.BOOK_SLOT
    if any(w in low for w in OWN_PAYMENT):
        return Intent.PAYMENT_STATUS
    if any(w in low for w in OWN_APPLICATION):
        return Intent.APPLICATION_STATUS
    if prior in (Intent.APPLICATION_STATUS, Intent.PAYMENT_STATUS) and (
        APP_ID.search(context) or PAY_ID.search(context)
    ):
        return prior
    return None


# general "how / can I / where" questions: answered from the KB unless they name a record
HOWTO_WORDS: tuple[str, ...] = (
    "как ",
    "можно ли",
    "нужно ли",
    "где ",
    "что делать",
    "сколько",
    "how ",
    "where ",
    "what if",
    "қалай",
    "қайда",
    "қайдан",
    "не істеу",
    "қанша",
)
BOOK_VERBS: tuple[str, ...] = (
    "запиш",
    "записа",
    "book",
    "reserve",
    "sign me up",
    "жазыңыз",
    "жазып",
    "жазылғым",
    "жазылу",
)


def is_howto(text: str) -> bool:
    """General how-to question with no record id or exact date (FAQ, not a CRM action)."""
    if APP_ID.search(text) or PAY_ID.search(text) or SLOT_ID.search(text):
        return False
    if ISO_DATE.search(text):
        return False
    return has_any(text, HOWTO_WORDS)


def wants_booking(text: str) -> bool:
    """A concrete booking request: a slot id, or a date with a time or a booking verb."""
    if SLOT_ID.search(text):
        return True
    if ISO_DATE.search(text):
        return bool(HHMM.search(text)) or has_any(text, BOOK_VERBS)
    return False


def has_any(text: str, words: tuple[str, ...]) -> bool:
    low = f" {text.lower()} "  # padded so " pay " matches only the whole word
    return any(w in low for w in words)


APP_ID = re.compile(r"\bAPP-\d{6}\b")
PAY_ID = re.compile(r"\bPAY-\d{6}\b")
SLOT_ID = re.compile(r"\bSLOT-\d{4}\b")
PRT_ID = re.compile(r"\bPRT-\d{5}\b")
ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
HHMM = re.compile(r"\b([01]\d|2[0-3]):[0-5]\d\b")
# integer part (optionally grouped by spaces / commas) + optional 1-2 digit fraction
AMOUNT = re.compile(
    r"(?<![\d.,])(\d{1,3}(?:[ \u00a0\u202f,]\d{3})+|\d+)(?:[.,](\d{1,2}))?"
    r"\s?(?:тг|тенге|теңге|₸|kzt|tenge)(?![^\W\d_])",
    re.IGNORECASE,
)


def last_match(pattern: re.Pattern[str], texts: list[str]) -> str | None:
    """Newest match across ``texts`` (oldest first), so later turns override earlier ids."""
    found: str | None = None
    for text in texts:
        for m in pattern.finditer(text):
            found = m.group(0)
    return found


def parse_amount(texts: list[str]) -> int | None:
    """Newest KZT amount in whole tenge; the fraction is truncated (never round up a payment)."""
    found: re.Match[str] | None = None
    for text in texts:
        for m in AMOUNT.finditer(text):
            found = m
    if found is None:
        return None
    value = int(re.sub(r"\D", "", found.group(1)))
    return value or None
