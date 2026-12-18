"""Shared pytest fixtures. See docs/CONTRACT.md "Test fixtures" for the full list.

Every test runs with LLM_PROVIDER=fake, no Redis, in-memory MCP and a per-test SQLite
file, so nothing touches docker or a live LLM unless marked ``live_llm``.
"""

from __future__ import annotations

import datetime as dt
import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from agentops.core.config import DATA_DIR, Settings, get_settings, reset_settings_cache
from agentops.core.datasets import CRMSeed, KBArticle
from agentops.core.domain import (
    Application,
    ApplicationStatus,
    Participant,
    Payment,
    PaymentStatus,
    Program,
    Slot,
)
from agentops.core.types import Language
from agentops.llm.fake import FakeLLM

# Cross-module fixtures live in tests/fixtures/<owner>.py (one file per build agent).
pytest_plugins = [
    "tests.fixtures.crm",
    "tests.fixtures.rag_memory",
    "tests.fixtures.guardrails_obs",
    "tests.fixtures.agents",
    "tests.fixtures.api_panel",
]

TEST_ENV: dict[str, str] = {
    "APP_ENV": "test",
    "LLM_PROVIDER": "fake",
    "LLM_BASE_URL": "http://localhost:9/v1",  # unroutable: a live call would fail fast
    "LLM_MODEL": "fake-llm",
    "EMBED_MODEL": "",
    "REDIS_URL": "",
    "USE_FAKE_REDIS": "true",
    "CRM_MCP_TRANSPORT": "memory",
    "OTEL_ENABLED": "false",
    "LOG_JSON": "true",
    "TELEGRAM_BOT_TOKEN": "",
    "OPERATOR_ACCOUNTS": "op1:test-pass,op2:test-pass",
    "WEB_DEMO_LOGIN": "true",
}


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if os.environ.get("RUN_LIVE_LLM") == "1":
        return
    skip = pytest.mark.skip(reason="live LLM test; set RUN_LIVE_LLM=1")
    for item in items:
        if "live_llm" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def tmp_sqlite_url(tmp_path: Path) -> str:
    """Async SQLAlchemy URL for a fresh per-test SQLite file."""
    return f"sqlite+aiosqlite:///{(tmp_path / 'test.db').as_posix()}"


@pytest.fixture(autouse=True)
def settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tmp_sqlite_url: str
) -> Iterator[Settings]:
    """Test Settings, also returned by get_settings() for the duration of the test.

    Override per test with ``monkeypatch.setenv(...)`` + ``reset_settings_cache()``,
    or build ``Settings(...)`` directly and pass it explicitly.
    """
    if os.environ.get("RUN_LIVE_LLM") != "1":
        for key, value in TEST_ENV.items():
            monkeypatch.setenv(key, value)
    monkeypatch.setenv("DATABASE_URL", tmp_sqlite_url)
    monkeypatch.setenv("TRAINING_EXAMPLES_PATH", str(tmp_path / "training_examples.jsonl"))
    reset_settings_cache()
    yield get_settings()
    reset_settings_cache()


@pytest.fixture
def fake_llm() -> FakeLLM:
    """FakeLLM with the built-in keyword router; add rules with ``fake_llm.add_rule``."""
    return FakeLLM()


@pytest.fixture
def data_dir() -> Path:
    """Repo data/ dir (generated files may be absent until data/generate.py runs)."""
    return DATA_DIR


@pytest.fixture
def sample_kb() -> list[KBArticle]:
    """Two article groups x three languages; independent of the generated KB."""
    rows = [
        (
            "KB-0001",
            Language.RU,
            "Как стать резидентом технопарка",
            "Чтобы получить статус резидента, подайте заявку в личном кабинете. Срок рассмотрения "
            "заявки 10 рабочих дней.",
            ["residency"],
        ),
        (
            "KB-0001",
            Language.KK,
            "Технопарк резиденті қалай болуға болады",
            "Резидент мәртебесін алу үшін жеке кабинетте өтінім беріңіз. Өтінімді қарау мерзімі "
            "10 жұмыс күні.",
            ["residency"],
        ),
        (
            "KB-0001",
            Language.EN,
            "How to become a tech park resident",
            "To get resident status, submit an application in your personal account. Review takes "
            "10 business days.",
            ["residency"],
        ),
        (
            "KB-0002",
            Language.RU,
            "Оплата членского взноса",
            "Членский взнос оплачивается картой или переводом в течение 5 дней после одобрения.",
            ["payments"],
        ),
        (
            "KB-0002",
            Language.KK,
            "Мүшелік жарнаны төлеу",
            "Мүшелік жарна мақұлданғаннан кейін 5 күн ішінде картамен немесе аударыммен төленеді.",
            ["payments"],
        ),
        (
            "KB-0002",
            Language.EN,
            "Paying the membership fee",
            "The membership fee is paid by card or bank transfer within 5 days after approval.",
            ["payments"],
        ),
    ]
    return [
        KBArticle(
            id=f"{g}-{lang.value}",
            group_id=g,
            lang=lang,
            title=t,
            body=b,
            tags=tags,
            category=tags[0],
        )
        for g, lang, t, b, tags in rows
    ]


@pytest.fixture
def mini_crm_seed() -> CRMSeed:
    """Tiny valid CRM seed: 2 participants, 3 applications, 2 payments, 3 slots."""
    t0 = dt.datetime(2026, 11, 1, 9, 0, tzinfo=dt.UTC)
    participants = [
        Participant(
            id="PRT-00001",
            full_name="Айгерим Сапарова",
            company="Qazaq Robotics",
            bin="180540012343",
            iin="900101400013",
            email="aigerim@example.kz",
            phone="+77011234567",
            preferred_lang=Language.KK,
            telegram_id=1001,
            created_at=t0,
        ),
        Participant(
            id="PRT-00002",
            full_name="Ivan Petrov",
            company="Steppe AI",
            bin="190440023456",
            iin="850615300024",
            email="ivan@example.com",
            phone="+77779876543",
            preferred_lang=Language.RU,
            created_at=t0,
        ),
    ]
    applications = [
        Application(
            id="APP-000001",
            participant_id="PRT-00001",
            program=Program.RESIDENCY,
            status=ApplicationStatus.UNDER_REVIEW,
            created_at=t0,
            updated_at=t0,
        ),
        Application(
            id="APP-000002",
            participant_id="PRT-00002",
            program=Program.GRANT,
            status=ApplicationStatus.NEEDS_INFO,
            status_comment="missing charter",
            created_at=t0,
            updated_at=t0,
        ),
        Application(
            id="APP-000003",
            participant_id="PRT-00002",
            program=Program.RESIDENCY,
            status=ApplicationStatus.APPROVED,
            created_at=t0,
            updated_at=t0,
        ),
    ]
    payments = [
        Payment(
            id="PAY-000001",
            application_id="APP-000003",
            amount_kzt=50000,
            status=PaymentStatus.PAID,
            created_at=t0,
            paid_at=t0,
        ),
        Payment(
            id="PAY-000002",
            application_id="APP-000001",
            amount_kzt=50000,
            status=PaymentStatus.PENDING,
            created_at=t0,
        ),
    ]
    slots = [
        Slot(
            id="SLOT-0001",
            date=dt.date(2026, 12, 21),
            time=dt.time(10, 0),
            consultant="Consultant A",
        ),
        Slot(
            id="SLOT-0002",
            date=dt.date(2026, 12, 21),
            time=dt.time(11, 0),
            consultant="Consultant A",
            participant_id="PRT-00002",
        ),
        Slot(
            id="SLOT-0003",
            date=dt.date(2026, 12, 22),
            time=dt.time(15, 0),
            consultant="Consultant B",
        ),
    ]
    return CRMSeed(
        generated_at="2026-12-18",
        seed=0,
        participants=participants,
        applications=applications,
        payments=payments,
        slots=slots,
    )
