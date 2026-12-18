"""Rule-based kk/ru/en language detection.

Cheap first pass used everywhere; callers fall back to the LLM (router) when the
returned confidence is below ~0.6 (short or mixed-script messages).
"""

from __future__ import annotations

import re

from agentops.core.types import Language

KAZAKH_LETTERS = frozenset("әғқңөұүһіӘҒҚҢӨҰҮҺІ")

# Frequent Kazakh words written without Kazakh-specific letters.
_KK_MARKERS = frozenset(
    {
        "керек",
        "туралы",
        "бойынша",
        "және",
        "мен",
        "немесе",
        "дейін",
        "болады",
        "алу",
        "бар",
        "ма",
        "ме",
        "па",
        "пе",
        "ба",
        "бе",
        "сәлем",
        "рахмет",
        "иә",
        "жоқ",
        "калай",
        "кандай",
    }
)
_RU_MARKERS = frozenset(
    {
        "и",
        "в",
        "не",
        "на",
        "что",
        "как",
        "мне",
        "моя",
        "мой",
        "где",
        "когда",
        "это",
        "для",
        "здравствуйте",
        "привет",
        "спасибо",
        "пожалуйста",
        "можно",
        "есть",
        "ли",
        "заявка",
    }
)
_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


def _is_cyrillic(ch: str) -> bool:
    return 0x0400 <= ord(ch) <= 0x04FF


def detect_language(text: str, default: Language = Language.RU) -> tuple[Language, float]:
    """Return (language, confidence in [0, 1]); confidence 0.0 means "no signal"."""
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return default, 0.0

    kk_letters = sum(ch in KAZAKH_LETTERS for ch in letters)
    cyr = sum(_is_cyrillic(ch) for ch in letters)
    lat = sum("a" <= ch.lower() <= "z" for ch in letters)
    words = [w.lower() for w in _WORD_RE.findall(text)]

    if lat > cyr:
        conf = lat / len(letters)
        # short Latin strings ("ok", an id) are weak evidence
        return Language.EN, round(min(1.0, conf * min(1.0, len(letters) / 8)), 3)

    if kk_letters:
        # a single Kazakh letter is already strong evidence: Russian never uses them
        return Language.KK, round(min(1.0, 0.7 + 0.1 * kk_letters), 3)

    kk_hits = sum(w in _KK_MARKERS for w in words)
    ru_hits = sum(w in _RU_MARKERS for w in words)
    if kk_hits > ru_hits:
        return Language.KK, round(min(0.85, 0.5 + 0.15 * kk_hits), 3)
    base = 0.55 + 0.1 * ru_hits + 0.02 * min(len(words), 10)
    return Language.RU, round(min(0.95, base), 3)
