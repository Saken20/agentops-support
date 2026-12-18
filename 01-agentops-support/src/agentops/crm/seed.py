"""Load a ``CRMSeed`` (data/crm_seed.json) into the CRM tables."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from enum import Enum
from typing import Any

from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from agentops.core.datasets import CRMSeed
from agentops.core.logging import get_logger
from agentops.crm.models import (
    ApplicationRow,
    CRMBase,
    ParticipantRow,
    PaymentRow,
    SlotRow,
    TicketRow,
)

log = get_logger(__name__)


def _rows(model: type[CRMBase], records: Iterable[BaseModel]) -> list[Any]:
    # python-mode dump keeps date/datetime objects; enums become their str values
    return [model(**{k: _plain(v) for k, v in r.model_dump().items()}) for r in records]


def _plain(value: Any) -> Any:
    return value.value if isinstance(value, Enum) else value


async def load_seed(
    session_factory: async_sessionmaker[AsyncSession],
    seed: CRMSeed,
    *,
    if_empty: bool = True,
) -> int:
    """Insert every seed record; returns rows inserted (0 if skipped because DB has data)."""
    async with session_factory() as session:
        if if_empty:
            existing = await session.scalar(select(func.count()).select_from(ParticipantRow))
            if existing:
                log.info("crm_seed_skipped", existing_participants=existing)
                return 0
        # insert in FK order; flush between groups so PostgreSQL sees parents first
        groups: Sequence[tuple[type[CRMBase], Sequence[BaseModel]]] = (
            (ParticipantRow, seed.participants),
            (ApplicationRow, seed.applications),
            (PaymentRow, seed.payments),
            (SlotRow, seed.slots),
            (TicketRow, seed.tickets),
        )
        total = 0
        for model, records in groups:
            rows = _rows(model, records)
            session.add_all(rows)
            await session.flush()
            total += len(rows)
        await session.commit()
    log.info("crm_seed_loaded", rows=total, participants=len(seed.participants))
    return total


__all__ = ["load_seed"]
