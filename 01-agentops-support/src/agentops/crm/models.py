"""SQLAlchemy 2 ORM tables for the mock CRM.

Columns mirror ``agentops.core.domain`` 1:1 so rows convert with ``Model.model_validate(row)``.
Enums are stored as plain strings (portable between SQLite and PostgreSQL, no ALTER TYPE).
"""

from __future__ import annotations

import datetime as dt
from typing import Any

from sqlalchemy import (
    BigInteger,
    Date,
    DateTime,
    Dialect,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    Time,
    TypeDecorator,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class UTCDateTime(TypeDecorator[dt.datetime]):
    """Timezone-aware UTC datetimes on every backend.

    SQLite drops tzinfo on round-trip; re-attaching UTC keeps domain models and JSON
    output identical between the SQLite test DB and PostgreSQL.
    """

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value: Any, dialect: Dialect) -> dt.datetime | None:
        if value is None:
            return None
        if not isinstance(value, dt.datetime):
            raise TypeError(f"expected datetime, got {type(value).__name__}")
        aware: dt.datetime = value if value.tzinfo else value.replace(tzinfo=dt.UTC)
        return aware.astimezone(dt.UTC)

    def process_result_value(self, value: Any, dialect: Dialect) -> dt.datetime | None:
        if value is None:
            return None
        if not isinstance(value, dt.datetime):
            raise TypeError(f"expected datetime, got {type(value).__name__}")
        if value.tzinfo is None:
            return value.replace(tzinfo=dt.UTC)
        return value.astimezone(dt.UTC)


class CRMBase(DeclarativeBase):
    """Metadata for CRM tables only (panel tables use their own base on the same DB)."""


class ParticipantRow(CRMBase):
    __tablename__ = "participants"

    id: Mapped[str] = mapped_column(String(16), primary_key=True)
    full_name: Mapped[str] = mapped_column(String(200))
    company: Mapped[str] = mapped_column(String(200))
    bin: Mapped[str] = mapped_column(String(12), index=True)
    iin: Mapped[str] = mapped_column(String(12), index=True)
    email: Mapped[str] = mapped_column(String(200), index=True)
    phone: Mapped[str] = mapped_column(String(32), index=True)
    preferred_lang: Mapped[str] = mapped_column(String(2))
    telegram_id: Mapped[int | None] = mapped_column(BigInteger, unique=True, nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(UTCDateTime())


class ApplicationRow(CRMBase):
    __tablename__ = "applications"
    __table_args__ = (Index("ix_applications_participant_created", "participant_id", "created_at"),)

    id: Mapped[str] = mapped_column(String(16), primary_key=True)
    participant_id: Mapped[str] = mapped_column(ForeignKey("participants.id"))
    program: Mapped[str] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(32))
    status_comment: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(UTCDateTime())
    updated_at: Mapped[dt.datetime] = mapped_column(UTCDateTime())


class PaymentRow(CRMBase):
    __tablename__ = "payments"

    id: Mapped[str] = mapped_column(String(16), primary_key=True)
    application_id: Mapped[str] = mapped_column(ForeignKey("applications.id"), index=True)
    amount_kzt: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(32))
    created_at: Mapped[dt.datetime] = mapped_column(UTCDateTime())
    paid_at: Mapped[dt.datetime | None] = mapped_column(UTCDateTime(), nullable=True)


class SlotRow(CRMBase):
    __tablename__ = "slots"
    __table_args__ = (Index("ix_slots_date_time", "date", "time"),)

    id: Mapped[str] = mapped_column(String(16), primary_key=True)
    date: Mapped[dt.date] = mapped_column(Date)
    time: Mapped[dt.time] = mapped_column(Time)
    consultant: Mapped[str] = mapped_column(String(200))
    topic: Mapped[str] = mapped_column(String(100), default="consultation")
    participant_id: Mapped[str | None] = mapped_column(
        ForeignKey("participants.id"), nullable=True, index=True
    )


class TicketRow(CRMBase):
    __tablename__ = "tickets"

    id: Mapped[str] = mapped_column(String(16), primary_key=True)
    participant_id: Mapped[str | None] = mapped_column(
        ForeignKey("participants.id"), nullable=True, index=True
    )
    subject: Mapped[str] = mapped_column(String(200))
    description: Mapped[str] = mapped_column(Text)
    category: Mapped[str] = mapped_column(String(32))
    priority: Mapped[str] = mapped_column(String(16))
    status: Mapped[str] = mapped_column(String(16), default="open")
    conversation_id: Mapped[str | None] = mapped_column(String(200), nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(UTCDateTime())


__all__ = [
    "ApplicationRow",
    "CRMBase",
    "ParticipantRow",
    "PaymentRow",
    "SlotRow",
    "TicketRow",
    "UTCDateTime",
]
