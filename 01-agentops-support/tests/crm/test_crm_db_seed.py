"""Engine helpers, schema and seeding."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pytest
from sqlalchemy import inspect, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine

from agentops.core.config import DATA_DIR
from agentops.core.datasets import CRMSeed, load_crm_seed
from agentops.core.domain import (
    Participant,
    Ticket,
    TicketCategory,
    TicketPriority,
)
from agentops.core.types import Language
from agentops.crm import CRMRepository, create_engine, create_session_factory, init_db, load_seed
from agentops.crm.models import ApplicationRow, ParticipantRow, UTCDateTime


async def test_init_db_creates_contract_tables(crm_engine: AsyncEngine) -> None:
    async with crm_engine.connect() as conn:
        tables = await conn.run_sync(lambda c: set(inspect(c).get_table_names()))
    assert {"participants", "applications", "payments", "slots", "tickets"} <= tables


async def test_init_db_is_idempotent(crm_engine: AsyncEngine) -> None:
    await init_db(crm_engine)  # second create_all must not fail


async def test_load_seed_counts_and_skips_when_not_empty(
    crm_engine: AsyncEngine, mini_crm_seed: CRMSeed
) -> None:
    factory = create_session_factory(crm_engine)
    seed = mini_crm_seed.model_copy(
        update={
            "tickets": [
                Ticket(
                    id="TCK-000007",
                    participant_id="PRT-00001",
                    subject="seeded",
                    description="seeded ticket",
                    category=TicketCategory.OTHER,
                    priority=TicketPriority.LOW,
                    created_at=dt.datetime(2026, 11, 2, tzinfo=dt.UTC),
                )
            ]
        }
    )
    inserted = await load_seed(factory, seed)
    assert inserted == 2 + 3 + 2 + 3 + 1
    assert await load_seed(factory, seed) == 0  # if_empty: already seeded

    # next ticket id continues after the seeded one
    from agentops.core.tools import CreateTicketArgs

    ticket = await CRMRepository(factory).create_ticket(
        CreateTicketArgs(subject="next one", description="text")
    )
    assert ticket.id == "TCK-000008"


async def test_load_seed_force_duplicates_fail(
    crm_engine: AsyncEngine, mini_crm_seed: CRMSeed
) -> None:
    factory = create_session_factory(crm_engine)
    await load_seed(factory, mini_crm_seed)
    with pytest.raises(IntegrityError):
        await load_seed(factory, mini_crm_seed, if_empty=False)


async def test_enums_stored_as_plain_strings(
    crm_repo: CRMRepository, crm_engine: AsyncEngine
) -> None:
    async with crm_engine.connect() as conn:
        status = await conn.scalar(text("SELECT status FROM applications WHERE id='APP-000001'"))
        lang = await conn.scalar(
            text("SELECT preferred_lang FROM participants WHERE id='PRT-00001'")
        )
    assert (status, lang) == ("under_review", "kk")


async def test_sqlite_foreign_keys_enforced(
    crm_repo: CRMRepository, crm_engine: AsyncEngine
) -> None:
    factory = create_session_factory(crm_engine)
    async with factory() as s:
        s.add(
            ApplicationRow(
                id="APP-000099",
                participant_id="PRT-09999",
                program="grant",
                status="submitted",
                created_at=dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
                updated_at=dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
            )
        )
        with pytest.raises(IntegrityError):
            await s.commit()


async def test_in_memory_sqlite_shares_one_database(mini_crm_seed: CRMSeed) -> None:
    engine = create_engine("sqlite+aiosqlite:///:memory:")
    try:
        await init_db(engine)
        factory = create_session_factory(engine)
        await load_seed(factory, mini_crm_seed)
        # a different session must see the seeded rows (StaticPool)
        assert await CRMRepository(factory).count_participants() == 2
    finally:
        await engine.dispose()


async def test_naive_datetimes_are_stored_as_utc(crm_engine: AsyncEngine) -> None:
    factory = create_session_factory(crm_engine)
    async with factory() as s:
        s.add(
            ParticipantRow(
                id="PRT-00077",
                full_name="Test",
                company="Co",
                bin="000000000000",
                iin="000000000000",
                email="t@example.com",
                phone="+77000000000",
                preferred_lang="en",
                created_at=dt.datetime(2026, 1, 1, 12, 0),  # naive -> treated as UTC
            )
        )
        await s.commit()
    async with factory() as s:
        row = (await s.scalars(select(ParticipantRow))).one()
    p = Participant.model_validate(row)
    assert p.created_at == dt.datetime(2026, 1, 1, 12, 0, tzinfo=dt.UTC)
    assert p.preferred_lang is Language.EN


def test_utc_datetime_rejects_non_datetimes() -> None:
    col = UTCDateTime()
    with pytest.raises(TypeError):
        col.process_bind_param("2026-01-01", dialect=None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        col.process_result_value("2026-01-01", dialect=None)  # type: ignore[arg-type]
    assert col.process_bind_param(None, dialect=None) is None  # type: ignore[arg-type]
    assert col.process_result_value(None, dialect=None) is None  # type: ignore[arg-type]
    aware = dt.datetime(2026, 1, 1, 6, 0, tzinfo=dt.timezone(dt.timedelta(hours=5)))
    assert col.process_result_value(aware, dialect=None) == aware  # type: ignore[arg-type]
    assert col.process_result_value(aware, dialect=None).tzinfo is dt.UTC  # type: ignore[arg-type,union-attr]


def test_postgres_engine_builds_without_connecting() -> None:
    engine = create_engine("postgresql+asyncpg://u:p@localhost:5432/db")
    assert engine.dialect.name == "postgresql"


async def test_generated_seed_loads_if_present(tmp_path: Path) -> None:
    path = DATA_DIR / "crm_seed.json"
    if not path.exists():
        pytest.skip("data/crm_seed.json not generated yet")
    seed = load_crm_seed(path)
    engine = create_engine(f"sqlite+aiosqlite:///{(tmp_path / 'full.db').as_posix()}")
    try:
        await init_db(engine)
        inserted = await load_seed(create_session_factory(engine), seed)
        assert inserted >= len(seed.participants)
        repo = CRMRepository(create_session_factory(engine))
        assert await repo.count_participants() == len(seed.participants)
        assert await repo.latest_application("PRT-00001") is not None
    finally:
        await engine.dispose()
