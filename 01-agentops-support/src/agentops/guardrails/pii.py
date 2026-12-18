"""PII detection and masking: Kazakhstan IIN, KZ phones, emails, bank cards.

Pure functions / no I/O. ``RegexPIIMasker.mask`` gives irreversible ``[IIN]``-style
placeholders (logs, traces, memory); ``mask_reversible`` + ``PIIVault`` give numbered
placeholders (``[PHONE_1]``) so an answer produced from masked text can be re-hydrated
before it goes back to the same user.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, MutableMapping
from dataclasses import dataclass, field
from typing import Any

from agentops.core.iin import is_valid_iin
from agentops.core.logging import set_pii_masker
from agentops.core.protocols import PIIMasker
from agentops.core.types import PIIKind, PIIMatch

__all__ = [
    "PLACEHOLDERS",
    "MaskedText",
    "PIIMaskingProcessor",
    "PIIVault",
    "RegexPIIMasker",
    "install_log_masking",
    "luhn_valid",
    "rehydrate",
]

PLACEHOLDERS: dict[PIIKind, str] = {
    PIIKind.IIN: "[IIN]",
    PIIKind.PHONE: "[PHONE]",
    PIIKind.EMAIL: "[EMAIL]",
    PIIKind.CARD: "[CARD]",
}

# Ties on overlapping spans of equal length go to the more specific kind.
_PRIORITY: dict[PIIKind, int] = {
    PIIKind.EMAIL: 0,
    PIIKind.CARD: 1,
    PIIKind.IIN: 2,
    PIIKind.PHONE: 3,
}

# A digit run right after another digit, '+', '/', or '<digit>.' / '<digit>-' is part of a
# longer number or id (APP-000123, 12.5); a letter or "тел." before it is fine ("ИИН961...").
_NOT_ID_BEFORE = r"(?<![\d+/])(?<!\d[.\-])"
_NOT_ID_AFTER = r"(?!\d|[\-/.]\d)"

# 12 digits, compact or grouped 6+6 / 4+4+4 / 3+3+3+3 with one consistent separator
_IIN_RE = re.compile(
    _NOT_ID_BEFORE
    + r"(\d{12}|\d{6}[ \-]\d{6}|\d{4}([ \-])\d{4}\2\d{4}|\d{3}([ \-])\d{3}\3\d{3}\3\d{3})"
    + _NOT_ID_AFTER
)

_SEP = r"[ \- ]?"
# KZ mobile operator codes; a bare 10-digit 7xxxxxxxxx is only a phone with one of these
_MOBILE_CODE = r"7(?:0[0-8]|47|7[15-8])"
_PHONE_RE = re.compile(
    _NOT_ID_BEFORE + r"(?:"
    # +7 / 7 / 8 country-or-trunk prefix, then 7xx operator/city code, then 7 digits
    r"(?:(?:\+\s?7|8|7)" + _SEP + r"\(?\s?7\d{2}\s?\)?" + _SEP + r"|"
    # bare local form only when the code is visibly delimited: (701) ... / 701-...
    r"\(7\d{2}\)" + _SEP + r"|"
    r"7\d{2}[ \-])"
    r"\d(?:" + _SEP + r"\d){6}"
    r"|" + _MOBILE_CODE + r"\d{7}"
    r")" + _NOT_ID_AFTER
)

_EMAIL_RE = re.compile(
    r"(?<![\w.+\-])[A-Za-z0-9][A-Za-z0-9._%+\-]{0,63}@"
    r"(?:[A-Za-z0-9](?:[A-Za-z0-9\-]{0,61}[A-Za-z0-9])?\.)+[A-Za-z]{2,24}(?![\w\-])"
)

# 13-19 digits, optionally grouped by single spaces/hyphens (4-4-4-4, 4-6-5, ...).
_CARD_RE = re.compile(_NOT_ID_BEFORE + r"(\d(?:[ \-]?\d){12,18})" + _NOT_ID_AFTER)

_VAULT_TOKEN_RE = re.compile(r"\[(IIN|PHONE|EMAIL|CARD)_(\d+)\]")


def luhn_valid(digits: str) -> bool:
    """Luhn checksum used by every major card scheme."""
    if not digits.isdigit():
        return False
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _digits(text: str) -> str:
    return "".join(ch for ch in text if ch.isdigit())


def _resolve_overlaps(matches: Iterable[PIIMatch]) -> list[PIIMatch]:
    """Keep non-overlapping matches: longest span first, then kind priority."""
    ordered = sorted(matches, key=lambda m: (-(m.end - m.start), _PRIORITY[m.kind], m.start))
    kept: list[PIIMatch] = []
    for m in ordered:
        if all(m.end <= k.start or m.start >= k.end for k in kept):
            kept.append(m)
    return sorted(kept, key=lambda m: m.start)


@dataclass(frozen=True)
class MaskedText:
    """Result of reversible masking: text with numbered placeholders + their originals."""

    text: str
    mapping: dict[str, str]
    matches: tuple[PIIMatch, ...] = ()

    @property
    def has_pii(self) -> bool:
        return bool(self.matches)


@dataclass
class PIIVault:
    """Per-conversation placeholder table; the same value always gets the same token.

    Keep it in process memory only: persisting it would store the raw PII we masked.
    """

    _by_value: dict[tuple[PIIKind, str], str] = field(default_factory=dict)
    _by_token: dict[str, str] = field(default_factory=dict)
    _counters: dict[PIIKind, int] = field(default_factory=dict)

    def token_for(self, kind: PIIKind, value: str) -> str:
        key = (kind, value)
        token = self._by_value.get(key)
        if token is None:
            n = self._counters.get(kind, 0) + 1
            self._counters[kind] = n
            token = f"[{kind.value.upper()}_{n}]"
            self._by_value[key] = token
            self._by_token[token] = value
        return token

    @property
    def mapping(self) -> dict[str, str]:
        return dict(self._by_token)

    def rehydrate(self, text: str) -> str:
        """Replace known numbered placeholders with the original values."""
        return rehydrate(text, self._by_token)

    def __len__(self) -> int:
        return len(self._by_token)


def rehydrate(text: str, mapping: Mapping[str, str]) -> str:
    """Inverse of ``mask_reversible``; unknown tokens (LLM hallucinations) stay as-is."""

    def _sub(m: re.Match[str]) -> str:
        return mapping.get(m.group(0), m.group(0))

    return _VAULT_TOKEN_RE.sub(_sub, text)


class RegexPIIMasker:
    """Regex + checksum PII masker; implements ``core.protocols.PIIMasker``."""

    def __init__(
        self,
        kinds: Iterable[PIIKind] | None = None,
        *,
        check_iin_date: bool = True,
    ) -> None:
        self.kinds: frozenset[PIIKind] = (
            frozenset(kinds) if kinds is not None else frozenset(PIIKind)
        )
        self.check_iin_date = check_iin_date

    # ------------------------------------------------------------------ detection

    def _find_iin(self, text: str) -> Iterable[PIIMatch]:
        for m in _IIN_RE.finditer(text):
            value = m.group(1)
            # checksum keeps random 12-digit numbers (order ids, amounts) unmasked
            if is_valid_iin(_digits(value), check_date=self.check_iin_date):
                yield PIIMatch(kind=PIIKind.IIN, start=m.start(1), end=m.end(1), value=value)

    def _find_phone(self, text: str) -> Iterable[PIIMatch]:
        for m in _PHONE_RE.finditer(text):
            digits = _digits(m.group(0))
            if len(digits) in (10, 11):
                yield PIIMatch(kind=PIIKind.PHONE, start=m.start(), end=m.end(), value=m.group(0))

    def _find_email(self, text: str) -> Iterable[PIIMatch]:
        for m in _EMAIL_RE.finditer(text):
            yield PIIMatch(kind=PIIKind.EMAIL, start=m.start(), end=m.end(), value=m.group(0))

    def _find_card(self, text: str) -> Iterable[PIIMatch]:
        for m in _CARD_RE.finditer(text):
            raw = m.group(1)
            digits = _digits(raw)
            if not 13 <= len(digits) <= 19 or not luhn_valid(digits):
                continue
            # mixed separators ("1234 5678-9012 ...") are rarely cards and often phone lists
            if " " in raw and "-" in raw:
                continue
            yield PIIMatch(kind=PIIKind.CARD, start=m.start(1), end=m.end(1), value=raw)

    def find(self, text: str) -> list[PIIMatch]:
        if not text:
            return []
        found: list[PIIMatch] = []
        if PIIKind.EMAIL in self.kinds:
            found.extend(self._find_email(text))
        if PIIKind.CARD in self.kinds:
            found.extend(self._find_card(text))
        if PIIKind.IIN in self.kinds:
            found.extend(self._find_iin(text))
        if PIIKind.PHONE in self.kinds:
            found.extend(self._find_phone(text))
        return _resolve_overlaps(found)

    # ------------------------------------------------------------------ masking

    def mask(self, text: str) -> str:
        matches = self.find(text)
        if not matches:
            return text
        out: list[str] = []
        pos = 0
        for m in matches:
            out.append(text[pos : m.start])
            out.append(PLACEHOLDERS[m.kind])
            pos = m.end
        out.append(text[pos:])
        return "".join(out)

    def mask_reversible(self, text: str, vault: PIIVault | None = None) -> MaskedText:
        """Mask with numbered tokens; pass a shared ``vault`` to keep tokens stable per dialog."""
        vault = vault if vault is not None else PIIVault()
        matches = self.find(text)
        out: list[str] = []
        used: dict[str, str] = {}
        pos = 0
        for m in matches:
            token = vault.token_for(m.kind, m.value)
            used[token] = m.value
            out.append(text[pos : m.start])
            out.append(token)
            pos = m.end
        out.append(text[pos:])
        return MaskedText(text="".join(out), mapping=used, matches=tuple(matches))

    def mask_obj(self, value: Any) -> Any:
        """Recursively mask strings inside dicts/lists/tuples (tool args, span payloads)."""
        if isinstance(value, str):
            return self.mask(value)
        if isinstance(value, dict):
            return {k: self.mask_obj(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.mask_obj(v) for v in value]
        if isinstance(value, tuple):
            return tuple(self.mask_obj(v) for v in value)
        return value

    def contains_pii(self, text: str) -> bool:
        return bool(self.find(text))


class PIIMaskingProcessor:
    """structlog processor bound to a specific masker (for pipelines not using core.logging)."""

    def __init__(self, masker: PIIMasker | None = None) -> None:
        self.masker: PIIMasker = masker if masker is not None else RegexPIIMasker()

    def _mask(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.masker.mask(value)
        if isinstance(value, dict):
            return {k: self._mask(v) for k, v in value.items()}
        if isinstance(value, list | tuple):
            return type(value)(self._mask(v) for v in value)
        return value

    def __call__(
        self, _logger: Any, _method: str, event_dict: MutableMapping[str, Any]
    ) -> MutableMapping[str, Any]:
        for key, value in list(event_dict.items()):
            event_dict[key] = self._mask(value)
        return event_dict


def install_log_masking(masker: PIIMasker | None = None) -> PIIMasker:
    """Plug a masker into ``core.logging``'s global processor hook; returns the active one."""
    active: PIIMasker = masker if masker is not None else RegexPIIMasker()
    set_pii_masker(active)
    return active
