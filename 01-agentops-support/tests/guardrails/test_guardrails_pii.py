from __future__ import annotations

import io
import json
import logging
import random
from collections.abc import Iterator

import pytest

from agentops.core.iin import checksum_digit, generate_iin, has_valid_checksum
from agentops.core.logging import configure_logging, get_logger, get_pii_masker, set_pii_masker
from agentops.core.protocols import PIIMasker
from agentops.core.types import PIIKind
from agentops.guardrails import (
    PIIMaskingProcessor,
    PIIVault,
    RegexPIIMasker,
    install_log_masking,
    luhn_valid,
    rehydrate,
)

RNG = random.Random(20261218)
IINS = [generate_iin(RNG) for _ in range(5)]
IIN = IINS[0]


def _bad_checksum(iin: str) -> str:
    """Same digits, wrong check digit -> must not be treated as an IIN."""
    for d in "0123456789":
        cand = iin[:11] + d
        if not has_valid_checksum(cand):
            return cand
    raise AssertionError("unreachable")


@pytest.fixture
def masker() -> RegexPIIMasker:
    return RegexPIIMasker()


def test_implements_protocol(masker: RegexPIIMasker) -> None:
    assert isinstance(masker, PIIMasker)


# --------------------------------------------------------------------------- IIN


@pytest.mark.parametrize("iin", IINS)
@pytest.mark.parametrize(
    "template",
    [
        "Мой ИИН {v}",
        "Менің ЖСН-ім: {v}.",
        "My IIN is {v}, please check",
        "ИИН:{v}",
        "({v})",
        "{v}",
    ],
)
def test_iin_masked(masker: RegexPIIMasker, iin: str, template: str) -> None:
    text = template.format(v=iin)
    out = masker.mask(text)
    assert iin not in out
    assert "[IIN]" in out
    assert [m.kind for m in masker.find(text)] == [PIIKind.IIN]


@pytest.mark.parametrize("iin", IINS)
def test_iin_with_bad_checksum_not_masked(masker: RegexPIIMasker, iin: str) -> None:
    bad = _bad_checksum(iin)
    text = f"Номер договора {bad}"
    assert masker.mask(text) == text


@pytest.mark.parametrize(
    "number",
    ["123456789012", "000000000001", "999999999999", "202612180001"],
)
def test_random_12_digit_numbers_not_masked(masker: RegexPIIMasker, number: str) -> None:
    if has_valid_checksum(number):
        pytest.skip("accidentally checksum-valid")
    assert masker.mask(f"order {number}") == f"order {number}"


def test_iin_checksum_valid_but_bad_date_not_masked() -> None:
    # month 13 never exists; find a checksum-valid tail for it
    for serial in range(10000):
        first11 = f"9013013{serial:04d}"
        k = checksum_digit(first11)
        if k is not None:
            number = f"{first11}{k}"
            break
    assert RegexPIIMasker().mask(number) == number
    assert RegexPIIMasker(check_iin_date=False).mask(number) == "[IIN]"


def test_iin_inside_longer_digit_run_not_masked(masker: RegexPIIMasker) -> None:
    text = f"{IIN}7"  # 13 digits: not an IIN (and not Luhn-valid by construction below)
    if luhn_valid(text):
        pytest.skip("accidentally Luhn-valid")
    assert masker.mask(text) == text


# --------------------------------------------------------------------------- phones


@pytest.mark.parametrize(
    "phone",
    [
        "+7 701 123 45 67",
        "+77011234567",
        "+7 (701) 123-45-67",
        "+7(701)1234567",
        "+7-701-123-45-67",
        "8 701 123 45 67",
        "87011234567",
        "8(701)123-45-67",
        "8 (777) 765 43 21",
        "8-747-765-4321",
        "7 705 111 22 33",
        "77071112233",
        "+7 727 250 00 00",  # Almaty landline
        "(701) 123-45-67",
        "701-123-45-67",
        "701 123 45 67",
        "+7 701 123 4567",
    ],
)
@pytest.mark.parametrize("template", ["Мой номер {v}", "Нөмірім: {v}.", "call me at {v}, thanks"])
def test_phones_masked(masker: RegexPIIMasker, phone: str, template: str) -> None:
    text = template.format(v=phone)
    out = masker.mask(text)
    assert "[PHONE]" in out, out
    assert phone not in out
    assert not any(ch.isdigit() for ch in out), out


@pytest.mark.parametrize(
    "text",
    [
        "+7 495 123 45 67",  # Moscow code, not a KZ 7xx number
        "Сумма 750 000 тг",
        "Оплата 1 500 000 ₸",
        "Встреча 2026-12-18 в 17:00",
        "Слот SLOT-0001, заявка APP-000123, платёж PAY-000001",
        "Тикет TCK-000045 и участник PRT-00001",
        "Код 7011",
        "Version 7.701.123",
        "id 7011234567890",
    ],
)
def test_non_phone_numbers_untouched(masker: RegexPIIMasker, text: str) -> None:
    assert masker.mask(text) == text


# --------------------------------------------------------------------------- emails


@pytest.mark.parametrize(
    "email",
    [
        "aigerim.n@mail.kz",
        "user+tag@example.com",
        "ivan_petrov-1@sub.domain.org",
        "A.B@Company.KZ",
    ],
)
def test_emails_masked(masker: RegexPIIMasker, email: str) -> None:
    out = masker.mask(f"Почта: {email}; спасибо")
    assert out == "Почта: [EMAIL]; спасибо"


@pytest.mark.parametrize("text", ["user@localhost", "no at sign.com", "@handle", "a@b"])
def test_non_emails_untouched(masker: RegexPIIMasker, text: str) -> None:
    assert masker.mask(text) == text


# --------------------------------------------------------------------------- cards


@pytest.mark.parametrize(
    "card",
    [
        "4111111111111111",
        "4111 1111 1111 1111",
        "4111-1111-1111-1111",
        "5555 5555 5555 4444",
        "378282246310005",  # Amex, 15 digits
        "3782 822463 10005",
        "6011111111111117",
        "4000056655665556",
    ],
)
def test_cards_masked(masker: RegexPIIMasker, card: str) -> None:
    out = masker.mask(f"Карта {card} не проходит")
    assert out == "Карта [CARD] не проходит"


@pytest.mark.parametrize(
    "text",
    [
        "4111111111111112",  # Luhn fails
        "4111 1111 1111 1112",
        "1234 5678 9012 3456",
        "4111 1111-1111 1111",  # mixed separators
    ],
)
def test_invalid_cards_untouched(masker: RegexPIIMasker, text: str) -> None:
    assert masker.mask(text) == text


def test_luhn() -> None:
    assert luhn_valid("79927398713")
    assert not luhn_valid("79927398710")
    assert not luhn_valid("4111a")


# --------------------------------------------------------------------------- combined


def test_multiple_kinds_in_order(masker: RegexPIIMasker) -> None:
    text = (
        f"Я Айгерим, ИИН {IIN}, тел +7 701 123 45 67, почта a.n@mail.kz, "
        "карта 4111 1111 1111 1111, заявка APP-000001 от 2026-12-18."
    )
    matches = masker.find(text)
    assert [m.kind for m in matches] == [PIIKind.IIN, PIIKind.PHONE, PIIKind.EMAIL, PIIKind.CARD]
    for m in matches:
        assert text[m.start : m.end] == m.value
    out = masker.mask(text)
    assert out == (
        "Я Айгерим, ИИН [IIN], тел [PHONE], почта [EMAIL], "
        "карта [CARD], заявка APP-000001 от 2026-12-18."
    )


def test_idempotent(masker: RegexPIIMasker) -> None:
    text = f"ИИН {IIN} и 87011234567"
    once = masker.mask(text)
    assert masker.mask(once) == once


def test_empty_and_clean(masker: RegexPIIMasker) -> None:
    assert masker.find("") == []
    assert masker.mask("") == ""
    assert masker.mask("Сәлеметсіз бе! Қалайсыз?") == "Сәлеметсіз бе! Қалайсыз?"
    assert not masker.contains_pii("hello")
    assert masker.contains_pii("hi a@b.kz")


def test_kind_filter() -> None:
    only_email = RegexPIIMasker(kinds=[PIIKind.EMAIL])
    text = f"{IIN} a@b.kz 87011234567"
    assert only_email.mask(text) == f"{IIN} [EMAIL] 87011234567"


def test_mask_obj_nested(masker: RegexPIIMasker) -> None:
    payload = {"query": f"ИИН {IIN}", "items": ["a@b.kz", 5, ("87011234567",)], "n": None}
    out = masker.mask_obj(payload)
    assert out == {"query": "ИИН [IIN]", "items": ["[EMAIL]", 5, ("[PHONE]",)], "n": None}


# --------------------------------------------------------------------------- reversible


def test_reversible_roundtrip(masker: RegexPIIMasker) -> None:
    text = f"ИИН {IIN}, тел 87011234567, ещё раз тел 87011234567, почта x@y.kz"
    res = masker.mask_reversible(text)
    assert res.has_pii
    assert res.text == "ИИН [IIN_1], тел [PHONE_1], ещё раз тел [PHONE_1], почта [EMAIL_1]"
    assert res.mapping == {"[IIN_1]": IIN, "[PHONE_1]": "87011234567", "[EMAIL_1]": "x@y.kz"}
    assert rehydrate(res.text, res.mapping) == text


def test_vault_stable_across_turns(masker: RegexPIIMasker) -> None:
    vault = PIIVault()
    first = masker.mask_reversible("a@b.kz и c@d.kz", vault)
    second = masker.mask_reversible("напомню: c@d.kz", vault)
    assert first.text == "[EMAIL_1] и [EMAIL_2]"
    assert second.text == "напомню: [EMAIL_2]"
    assert len(vault) == 2
    answer = "Письмо отправлено на [EMAIL_2]; [EMAIL_9] неизвестен."
    assert vault.rehydrate(answer) == "Письмо отправлено на c@d.kz; [EMAIL_9] неизвестен."
    assert vault.mapping == {"[EMAIL_1]": "a@b.kz", "[EMAIL_2]": "c@d.kz"}


def test_reversible_no_pii(masker: RegexPIIMasker) -> None:
    res = masker.mask_reversible("Статус APP-000001?")
    assert not res.has_pii
    assert res.text == "Статус APP-000001?"
    assert res.mapping == {}


def test_plain_placeholders_not_rehydrated() -> None:
    assert rehydrate("[IIN] [PHONE_1]", {"[PHONE_1]": "x"}) == "[IIN] x"


# --------------------------------------------------------------------------- logging hook


@pytest.fixture
def restore_log_masker() -> Iterator[None]:
    prev = get_pii_masker()
    yield None
    set_pii_masker(prev)
    root = logging.getLogger()
    root.handlers = [h for h in root.handlers if h.get_name() != "agentops"]


@pytest.mark.usefixtures("restore_log_masker")
def test_install_log_masking_masks_structlog_events() -> None:
    stream = io.StringIO()
    configure_logging("INFO", json=True, stream=stream)
    active = install_log_masking()
    assert isinstance(active, RegexPIIMasker)
    assert get_pii_masker() is active
    get_logger("test.guardrails").info(
        "user_said", text=f"мой ИИН {IIN}", args={"phone": "+7 701 123 45 67"}
    )
    line = stream.getvalue().strip().splitlines()[-1]
    record = json.loads(line)
    assert record["text"] == "мой ИИН [IIN]"
    assert record["args"] == {"phone": "[PHONE]"}
    assert IIN not in line


@pytest.mark.usefixtures("restore_log_masker")
def test_install_log_masking_stdlib_logger() -> None:
    stream = io.StringIO()
    configure_logging("INFO", json=True, stream=stream)
    install_log_masking(RegexPIIMasker())
    logging.getLogger("uvicorn.test").warning("client a@b.kz connected")
    assert "[EMAIL]" in stream.getvalue()
    assert "a@b.kz" not in stream.getvalue()


def test_processor_standalone() -> None:
    proc = PIIMaskingProcessor()
    event = {"event": "x", "email": "a@b.kz", "nested": [{"iin": IIN}], "n": 3}
    out = proc(None, "info", event)
    assert out == {"event": "x", "email": "[EMAIL]", "nested": [{"iin": "[IIN]"}], "n": 3}


@pytest.mark.parametrize(
    "template",
    [
        "ИИН{v}",
        "iin{v}",
        "ИИН-{v}",
        "{v}ы",
        "тел.{v}",
    ],
)
def test_iin_glued_to_letters_masked(masker: RegexPIIMasker, template: str) -> None:
    text = template.format(v=IIN)
    assert IIN not in masker.mask(text)
    assert "[IIN]" in masker.mask(text)


@pytest.mark.parametrize(
    "spelling",
    [
        "{a} {b}",  # 6 + 6
        "{c}-{d}-{e}",  # 4-4-4
        "{c} {d} {e}",
    ],
)
def test_grouped_iin_masked(masker: RegexPIIMasker, spelling: str) -> None:
    text = "ИИН " + spelling.format(a=IIN[:6], b=IIN[6:], c=IIN[:4], d=IIN[4:8], e=IIN[8:])
    found = masker.find(text)
    assert [m.kind for m in found] == [PIIKind.IIN]
    assert masker.mask(text) == "ИИН [IIN]"


@pytest.mark.parametrize(
    "text",
    [
        "тел.87071234567",
        "тел87071234567",
        "тел 7011234567",
        "8 727 2 123456",
        "phone:87071234567",
    ],
)
def test_glued_and_bare_phones_masked(masker: RegexPIIMasker, text: str) -> None:
    masked = masker.mask(text)
    assert "[PHONE]" in masked
    assert not any(ch.isdigit() for ch in masked)


@pytest.mark.parametrize(
    "text",
    ["APP-000123", "PAY-000001 12.5", "2027-01-13 11:00", "SLOT-0042", "сумма 25 000,50 тг"],
)
def test_ids_dates_amounts_still_untouched(masker: RegexPIIMasker, text: str) -> None:
    assert masker.mask(text) == text
