"""Data access for the mock CRM. Returns ``core.domain`` models, never ORM rows.

Business errors raise ``ToolError("<ToolErrorCode>: <detail>")`` so the MCP server can pass
them through unchanged and the client can map the prefix to ``ToolResult.error_code``.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

from sqlalchemy import ColumnElement, Select, func, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import InstrumentedAttribute

from agentops.core.domain import (
    Application,
    ApplicationStatus,
    Participant,
    Payment,
    PaymentStatus,
    Slot,
    Ticket,
    TicketStatus,
)
from agentops.core.errors import ToolError
from agentops.core.logging import get_logger
from agentops.core.tools import (
    BookSlotArgs,
    CreatePaymentArgs,
    CreateTicketArgs,
    DeleteApplicationArgs,
    ToolErrorCode,
)
from agentops.core.types import utcnow
from agentops.crm.models import (
    ApplicationRow,
    CRMBase,
    ParticipantRow,
    PaymentRow,
    SlotRow,
    TicketRow,
)

log = get_logger(__name__)

RowT = TypeVar("RowT", bound=CRMBase)

_TG_QUERY = re.compile(r"^tg:(\d{1,20})$")
_ID_RETRIES = 5
# applications in these states can no longer be paid for
_CLOSED_APPLICATION = {ApplicationStatus.REJECTED.value, ApplicationStatus.WITHDRAWN.value}


def tool_error(code: ToolErrorCode, detail: str) -> ToolError:
    return ToolError(f"{code.value}: {detail}")


def _escape_like(text: str) -> str:
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _phone_digits(query: str) -> str | None:
    """Digits of a phone-like query, normalised to the stored ``7XXXXXXXXXX`` form."""
    digits = re.sub(r"\D", "", query)
    if len(digits) < 6 or len(digits) != len(re.sub(r"[\s()+\-]", "", query)):
        return None  # not purely a number with separators
    if len(digits) == 11 and digits.startswith("8"):
        digits = "7" + digits[1:]
    return digits


class CRMRepository:
    """Async repository over the CRM tables (one short session per call)."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._sf = session_factory

    # ------------------------------------------------------------------ reads

    async def get_participant(self, participant_id: str) -> Participant | None:
        async with self._sf() as s:
            row = await s.get(ParticipantRow, participant_id)
            return Participant.model_validate(row) if row else None

    async def get_application(self, application_id: str) -> Application | None:
        async with self._sf() as s:
            row = await s.get(ApplicationRow, application_id)
            return Application.model_validate(row) if row else None

    async def latest_application(self, participant_id: str) -> Application | None:
        async with self._sf() as s:
            row = await self._latest_application_row(s, participant_id)
            return Application.model_validate(row) if row else None

    async def search_participants(self, query: str, limit: int = 5) -> list[Participant]:
        """Substring search over name / company; identifiers (IIN, BIN, phone, email) match
        only exactly, so partial digits cannot be used to enumerate them. ``tg:<int>`` is an
        exact telegram_id lookup."""
        query = query.strip()
        if not query:
            return []
        stmt: Select[tuple[ParticipantRow]] = select(ParticipantRow)
        tg = _TG_QUERY.match(query)
        if tg:
            stmt = stmt.where(ParticipantRow.telegram_id == int(tg.group(1)))
        else:
            stmt = stmt.where(or_(*self._search_conditions(query)))
        stmt = stmt.order_by(ParticipantRow.id).limit(limit)
        async with self._sf() as s:
            rows = (await s.scalars(stmt)).all()
        return [Participant.model_validate(r) for r in rows]

    async def search_companies(self, query: str, limit: int = 5) -> list[str]:
        """Distinct company names containing ``query`` (public directory for end users)."""
        query = query.strip()
        if not query:
            return []
        pattern = f"%{_escape_like(query.lower())}%"
        stmt = (
            select(ParticipantRow.company)
            .where(func.lower(ParticipantRow.company).like(pattern, escape="\\"))
            .distinct()
            .order_by(ParticipantRow.company)
            .limit(limit)
        )
        async with self._sf() as s:
            return list((await s.scalars(stmt)).all())

    @staticmethod
    def _search_conditions(query: str) -> list[ColumnElement[bool]]:
        pattern = f"%{_escape_like(query.lower())}%"
        # lower() is Unicode-aware on PostgreSQL and on SQLite via crm.db's override
        conds: list[ColumnElement[bool]] = [
            func.lower(f).like(pattern, escape="\\")
            for f in (ParticipantRow.full_name, ParticipantRow.company)
        ]
        conds.append(func.lower(ParticipantRow.email) == query.lower())
        compact = re.sub(r"[\s\-]", "", query)
        if compact.isdigit() and len(compact) == 12:
            conds += [ParticipantRow.iin == compact, ParticipantRow.bin == compact]
        digits = _phone_digits(query)
        if digits and len(digits) == 10:
            digits = "7" + digits  # local 7xx... without the country code
        if digits and len(digits) == 11:
            conds.append(ParticipantRow.phone == f"+{digits}")
        return conds

    async def get_payments(
        self,
        *,
        payment_id: str | None = None,
        application_id: str | None = None,
        participant_id: str | None = None,
    ) -> list[Payment]:
        """Payments by id / application / participant (-> payments of the latest application)."""
        async with self._sf() as s:
            stmt = select(PaymentRow).order_by(PaymentRow.created_at, PaymentRow.id)
            if payment_id is not None:
                stmt = stmt.where(PaymentRow.id == payment_id)
            elif application_id is not None:
                stmt = stmt.where(PaymentRow.application_id == application_id)
            elif participant_id is not None:
                app = await self._latest_application_row(s, participant_id)
                if app is None:
                    return []
                stmt = stmt.where(PaymentRow.application_id == app.id)
            else:
                raise tool_error(ToolErrorCode.INVALID_ARGS, "a payment lookup key is required")
            rows = (await s.scalars(stmt)).all()
        return [Payment.model_validate(r) for r in rows]

    async def list_free_slots(
        self,
        date_from: dt.date | None = None,
        date_to: dt.date | None = None,
        limit: int = 5,
    ) -> list[Slot]:
        stmt = select(SlotRow).where(SlotRow.participant_id.is_(None))
        if date_from is not None:
            stmt = stmt.where(SlotRow.date >= date_from)
        if date_to is not None:
            stmt = stmt.where(SlotRow.date <= date_to)
        stmt = stmt.order_by(SlotRow.date, SlotRow.time, SlotRow.id).limit(limit)
        async with self._sf() as s:
            rows = (await s.scalars(stmt)).all()
        return [Slot.model_validate(r) for r in rows]

    # ------------------------------------------------------------------ writes

    async def book_slot(self, args: BookSlotArgs) -> Slot:
        """Book ``args.slot_id``, or the first free slot on ``args.date`` (at ``args.time``)."""
        async with self._sf() as s:
            await self._require_participant(s, args.participant_id)
            if args.slot_id is not None:
                row = await s.get(SlotRow, args.slot_id)
                if row is None:
                    raise tool_error(ToolErrorCode.NOT_FOUND, f"slot {args.slot_id}")
                if row.participant_id == args.participant_id:
                    return Slot.model_validate(row)  # idempotent re-booking
                if row.participant_id is not None:
                    raise tool_error(ToolErrorCode.CONFLICT, f"slot {args.slot_id} is taken")
                slot_id = row.id
            else:
                slot_id = await self._first_free_slot_id(s, args.date, args.time)
            # conditional UPDATE: atomic even if two users race for the same slot
            result = await s.execute(
                update(SlotRow)
                .where(SlotRow.id == slot_id, SlotRow.participant_id.is_(None))
                .values(participant_id=args.participant_id, topic=args.topic)
            )
            if _rowcount(result) != 1:
                await s.rollback()
                raise tool_error(ToolErrorCode.CONFLICT, f"slot {slot_id} is taken")
            await s.commit()
            row = await s.get(SlotRow, slot_id, populate_existing=True)
            assert row is not None
            log.info("crm_slot_booked", slot_id=slot_id, participant_id=args.participant_id)
            return Slot.model_validate(row)

    async def create_ticket(self, args: CreateTicketArgs) -> Ticket:
        async with self._sf() as s:
            if args.participant_id is not None:
                await self._require_participant(s, args.participant_id)

        async def insert(s: AsyncSession, new_id: str) -> TicketRow:
            row = TicketRow(
                id=new_id,
                participant_id=args.participant_id,
                subject=args.subject,
                description=args.description,
                category=args.category.value,
                priority=args.priority.value,
                status=TicketStatus.OPEN.value,
                conversation_id=args.conversation_id,
                created_at=utcnow(),
            )
            s.add(row)
            return row

        row = await self._insert_with_next_id(TicketRow.id, "TCK-", 6, insert)
        log.info("crm_ticket_created", ticket_id=row.id, participant_id=args.participant_id)
        return Ticket.model_validate(row)

    async def create_payment(self, args: CreatePaymentArgs) -> Payment:
        async with self._sf() as s:
            app = await s.get(ApplicationRow, args.application_id)
            if app is None:
                raise tool_error(ToolErrorCode.NOT_FOUND, f"application {args.application_id}")
            if app.status in _CLOSED_APPLICATION:
                raise tool_error(
                    ToolErrorCode.CONFLICT,
                    f"application {args.application_id} is {app.status}",
                )

        async def insert(s: AsyncSession, new_id: str) -> PaymentRow:
            row = PaymentRow(
                id=new_id,
                application_id=args.application_id,
                amount_kzt=args.amount_kzt,
                status=PaymentStatus.PENDING.value,
                created_at=utcnow(),
                paid_at=None,
            )
            s.add(row)
            return row

        row = await self._insert_with_next_id(PaymentRow.id, "PAY-", 6, insert)
        log.info("crm_payment_created", payment_id=row.id, application_id=args.application_id)
        return Payment.model_validate(row)

    async def delete_application(self, args: DeleteApplicationArgs) -> Application:
        """Soft delete: status -> withdrawn (idempotent)."""
        async with self._sf() as s:
            row = await s.get(ApplicationRow, args.application_id)
            if row is None:
                raise tool_error(ToolErrorCode.NOT_FOUND, f"application {args.application_id}")
            if row.status != ApplicationStatus.WITHDRAWN.value:
                row.status = ApplicationStatus.WITHDRAWN.value
                row.status_comment = args.reason or row.status_comment
                row.updated_at = utcnow()
                await s.commit()
                log.info("crm_application_withdrawn", application_id=row.id)
            return Application.model_validate(row)

    async def count_participants(self) -> int:
        async with self._sf() as s:
            return int(await s.scalar(select(func.count()).select_from(ParticipantRow)) or 0)

    # ------------------------------------------------------------------ helpers

    @staticmethod
    async def _latest_application_row(
        s: AsyncSession, participant_id: str
    ) -> ApplicationRow | None:
        stmt = (
            select(ApplicationRow)
            .where(ApplicationRow.participant_id == participant_id)
            .order_by(ApplicationRow.created_at.desc(), ApplicationRow.id.desc())
            .limit(1)
        )
        return (await s.scalars(stmt)).first()

    @staticmethod
    async def _require_participant(s: AsyncSession, participant_id: str) -> None:
        if await s.get(ParticipantRow, participant_id) is None:
            raise tool_error(ToolErrorCode.NOT_FOUND, f"participant {participant_id}")

    @staticmethod
    async def _first_free_slot_id(
        s: AsyncSession, date: dt.date | None, time: dt.time | None
    ) -> str:
        stmt = select(SlotRow.id).where(SlotRow.participant_id.is_(None), SlotRow.date == date)
        if time is not None:
            stmt = stmt.where(SlotRow.time == time)
        stmt = stmt.order_by(SlotRow.time, SlotRow.id).limit(1)
        slot_id = await s.scalar(stmt)
        if slot_id is None:
            when = f"{date}" + (f" {time.strftime('%H:%M')}" if time else "")
            raise tool_error(ToolErrorCode.CONFLICT, f"no free slot on {when}")
        return slot_id

    async def _insert_with_next_id(
        self,
        id_col: InstrumentedAttribute[str],
        prefix: str,
        width: int,
        insert: Callable[[AsyncSession, str], Awaitable[RowT]],
    ) -> RowT:
        """Allocate ``<prefix><n+1>`` and insert; retries if a concurrent insert took the id."""
        for _attempt in range(_ID_RETRIES):
            async with self._sf() as s:
                # ids are zero-padded, so the lexicographic max is the numeric max
                last = await s.scalar(select(func.max(id_col)).where(id_col.like(f"{prefix}%")))
                n = int(last[len(prefix) :]) + 1 if last else 1
                row = await insert(s, f"{prefix}{n:0{width}d}")
                try:
                    await s.commit()
                except IntegrityError:
                    await s.rollback()
                    continue
                return row
        raise tool_error(ToolErrorCode.INTERNAL, f"could not allocate a {prefix} id")


def _rowcount(result: Any) -> int:
    return int(getattr(result, "rowcount", 0) or 0)


__all__ = ["CRMBase", "CRMRepository", "tool_error"]
