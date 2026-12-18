"""Tokenizer / normaliser / stemming-lite for kk, ru, en."""

from __future__ import annotations

import pytest

from agentops.core.types import Language
from agentops.rag.text import STOP_WORDS, normalize, stem, tokenize


def test_normalize_lowercases_and_folds_yo_but_keeps_kazakh_letters() -> None:
    assert normalize("ЁЛКА Әже ҚАЗАҚ ӨТІНІМ") == "елка әже қазақ өтінім"


def test_tokenize_drops_punctuation_stop_words_and_single_letters() -> None:
    assert tokenize("What's the deadline?!", Language.EN) == ["deadline"]
    assert tokenize("?") == []
    assert tokenize("") == []


def test_tokenize_keeps_digits() -> None:
    assert "10" in tokenize("Срок 10 рабочих дней", Language.RU)
    assert "5" in tokenize("within 5 days", Language.EN)


@pytest.mark.parametrize(
    ("forms", "lang"),
    [
        (["резидента", "резидентом", "резиденту", "резидент"], Language.RU),
        (["заявка", "заявку", "заявки"], Language.RU),
        (["оплата", "оплатить"], Language.RU),
        (["fee", "fees"], Language.EN),
        (["application", "applications"], Language.EN),
        (["submit", "submitted", "submitting"], Language.EN),
        (["өтінім", "өтінімді", "өтінімнің"], Language.KK),
        (["жарна", "жарнаны", "жарнаға"], Language.KK),
    ],
)
def test_inflected_forms_share_a_stem(forms: list[str], lang: Language) -> None:
    stems = {stem(normalize(f), lang) for f in forms}
    assert len(stems) == 1, stems


def test_kazakh_loanword_meets_russian_form() -> None:
    # cross-lingual lexical overlap: kk "резиденті" and ru "резидента" -> same stem
    assert stem("резиденті", Language.KK) == stem("резидента", Language.RU) == "резидент"


def test_stem_script_rules_and_short_tokens() -> None:
    assert stem("cities") == "city"
    assert stem("business") == "business"  # "ss" endings are not plurals
    assert stem("abc") == "abc"
    assert stem("2026") == "2026"
    # tokens with Kazakh letters always use kk rules, even without a lang hint
    assert stem("кабинетте", Language.KK) == "кабинет"
    assert stem("мәртебесін") == "мәртебе"


def test_stop_words_per_language_and_union() -> None:
    assert "және" in STOP_WORDS[Language.KK]
    assert "пожалуйста" in STOP_WORDS[Language.RU]
    # lang=None removes every language's stop words (mixed queries)
    assert tokenize("және пожалуйста the резидент") == ["резидент"]
    # with a lang hint only that language (+ English) is removed
    assert "және" in tokenize("және резидент", Language.RU)


def test_tokenize_mixed_script_text() -> None:
    tokens = tokenize("Как оплатить membership fee және жарнаға?")
    assert tokens == ["оплат", "membership", "fee", "жарна"]
