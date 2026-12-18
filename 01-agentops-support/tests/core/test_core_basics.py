from __future__ import annotations

import random

import pytest
from pydantic import SecretStr, ValidationError

from agentops.core.config import Settings, get_settings
from agentops.core.embeddings import cosine, hash_embed
from agentops.core.iin import (
    checksum_digit,
    generate_bin,
    generate_iin,
    has_valid_checksum,
    is_valid_iin,
)
from agentops.core.lang import detect_language
from agentops.core.tools import DANGEROUS_TOOLS, TOOL_ARGS, BookSlotArgs, ToolName, is_dangerous
from agentops.core.types import (
    COARSE_INTENT,
    INTENT_ROUTE,
    Citation,
    Intent,
    Language,
    Message,
    PolicyAction,
    PolicyDecision,
    RetrievedChunk,
    Role,
    Route,
)

# ----------------------------------------------------------------- config


def test_settings_from_test_env(settings: Settings) -> None:
    assert settings.app_env == "test"
    assert settings.llm_provider == "fake"
    assert settings.database_url.startswith("sqlite+aiosqlite:///")
    assert get_settings() is get_settings()


@pytest.mark.parametrize(
    ("url", "mask_flag", "expected"),
    [
        ("http://localhost:11434/v1", None, False),
        ("http://vllm:8000/v1", None, False),
        ("https://api.openai.com/v1", None, True),
        ("http://localhost:11434/v1", True, True),
        ("https://api.example.com/v1", False, False),
    ],
)
def test_should_mask_llm_input(url: str, mask_flag: bool | None, expected: bool) -> None:
    s = Settings(_env_file=None, llm_base_url=url, llm_mask_pii=mask_flag)
    assert s.should_mask_llm_input is expected


def test_embed_base_url_falls_back_to_llm() -> None:
    s = Settings(_env_file=None, llm_base_url="http://x/v1", embed_base_url=None)
    assert s.effective_embed_base_url == "http://x/v1"
    assert isinstance(s.llm_api_key, SecretStr)


# ----------------------------------------------------------------- types


def test_every_intent_routed_and_coarse_mapped() -> None:
    assert set(INTENT_ROUTE) == set(Intent)
    assert set(COARSE_INTENT) == set(Intent)
    assert INTENT_ROUTE[Intent.COMPLAINT] is Route.ESCALATION
    assert INTENT_ROUTE[Intent.IRRELEVANT] is Route.REFUSE
    assert len(set(COARSE_INTENT.values()) - {"human_request"}) == 5


def test_message_to_openai() -> None:
    assert Message(role=Role.USER, content="hi").to_openai() == {"role": "user", "content": "hi"}
    tool_msg = Message(role=Role.TOOL, content="{}", name="book_slot").to_openai()
    assert tool_msg["name"] == "book_slot"


def test_retrieved_chunk_to_citation() -> None:
    chunk = RetrievedChunk(
        article_id="KB-0001-kk",
        group_id="KB-0001",
        lang=Language.KK,
        title="T",
        text="x" * 500,
        score=0.5,
    )
    cit = chunk.to_citation(snippet_chars=10)
    assert isinstance(cit, Citation)
    assert cit.snippet == "x" * 10 and cit.lang is Language.KK


def test_policy_decision_allowed() -> None:
    assert PolicyDecision(action=PolicyAction.ALLOW).allowed
    assert not PolicyDecision(action=PolicyAction.REQUIRE_APPROVAL).allowed


def test_models_forbid_extra_fields() -> None:
    with pytest.raises(ValidationError):
        Message.model_validate({"role": "user", "content": "x", "bogus": 1})


# ----------------------------------------------------------------- tools


def test_tool_catalogue_complete() -> None:
    assert set(TOOL_ARGS) == set(ToolName)
    assert is_dangerous("create_payment") and is_dangerous("delete_application")
    assert not is_dangerous("create_ticket")
    assert {t.value for t in DANGEROUS_TOOLS} == set(Settings(_env_file=None).dangerous_tools)


def test_tool_args_validation() -> None:
    args = BookSlotArgs.model_validate({"participant_id": "PRT-00001", "date": "2026-12-21"})
    assert args.date is not None and args.date.day == 21
    with pytest.raises(ValidationError):
        BookSlotArgs.model_validate({"participant_id": "bad"})


# ----------------------------------------------------------------- language


@pytest.mark.parametrize(
    ("text", "lang"),
    [
        ("Менің өтінімім қай кезеңде?", Language.KK),
        ("Сәлем, қалайсыз", Language.KK),
        ("Какой статус моей заявки?", Language.RU),
        ("What is the status of my application?", Language.EN),
        ("керек туралы бойынша", Language.KK),
    ],
)
def test_detect_language(text: str, lang: Language) -> None:
    detected, conf = detect_language(text)
    assert detected is lang
    assert conf >= 0.5


def test_detect_language_no_signal() -> None:
    assert detect_language("12345 !!!") == (Language.RU, 0.0)
    assert detect_language("", default=Language.EN) == (Language.EN, 0.0)
    _, conf = detect_language("ok")
    assert conf < 0.5


# ----------------------------------------------------------------- IIN


def test_iin_checksum_known_values() -> None:
    assert checksum_digit("90010140001") == 3
    assert has_valid_checksum("900101400013")
    assert not has_valid_checksum("900101400014")
    assert not has_valid_checksum("12345")
    assert not has_valid_checksum("90010140001a")


def test_iin_date_validation() -> None:
    assert is_valid_iin("900101400013")
    # valid checksum but month 13 is not a date
    first11 = "90130140001"
    check = checksum_digit(first11)
    if check is not None:
        assert not is_valid_iin(first11 + str(check))
        assert is_valid_iin(first11 + str(check), check_date=False)


def test_generated_iins_and_bins_are_valid_and_deterministic() -> None:
    rng = random.Random(42)
    iins = [generate_iin(rng) for _ in range(200)]
    assert all(is_valid_iin(i) for i in iins)
    rng1, rng2 = random.Random(7), random.Random(7)
    assert [generate_iin(rng1) for _ in range(5)] == [generate_iin(rng2) for _ in range(5)]
    bins = [generate_bin(random.Random(i)) for i in range(50)]
    assert all(has_valid_checksum(b) for b in bins)


# ----------------------------------------------------------------- embeddings


def test_hash_embed_properties() -> None:
    a = hash_embed("статус заявки", dim=128)
    b = hash_embed("статус моей заявки", dim=128)
    c = hash_embed("weather forecast tomorrow", dim=128)
    assert len(a) == 128
    assert abs(sum(x * x for x in a) - 1.0) < 1e-9
    assert cosine(a, b) > cosine(a, c)
    assert hash_embed("статус заявки", dim=128) == a
    assert hash_embed("   ", dim=8) == [0.0] * 8
    assert cosine([0.0, 0.0], [1.0, 0.0]) == 0.0


def test_blank_env_values_become_none(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("EMBED_API_KEY", "TELEGRAM_BOT_TOKEN", "LLM_MASK_PII", "REDIS_URL"):
        monkeypatch.setenv(key, "")
    s = Settings(_env_file=None)
    assert s.embed_api_key is None and s.telegram_bot_token is None
    assert s.llm_mask_pii is None and s.redis_url is None
