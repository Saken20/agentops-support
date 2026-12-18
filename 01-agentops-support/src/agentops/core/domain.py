"""Mock-CRM domain records (technopark participant support).

These Pydantic models are the wire format for the CRM seed file, for MCP tool outputs
and for SQLAlchemy row <-> model conversion in ``agentops.crm``.

ID formats (zero-padded, deterministic from the generator):
  participant ``PRT-00001`` · application ``APP-000001`` · payment ``PAY-000001``
  slot ``SLOT-0001`` · ticket ``TCK-000001``
"""

from __future__ import annotations

import datetime as dt
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from agentops.core.types import Language

PARTICIPANT_ID_RE = r"^PRT-\d{5}$"
APPLICATION_ID_RE = r"^APP-\d{6}$"
PAYMENT_ID_RE = r"^PAY-\d{6}$"
SLOT_ID_RE = r"^SLOT-\d{4}$"
TICKET_ID_RE = r"^TCK-\d{6}$"


class ApplicationStatus(StrEnum):
    SUBMITTED = "submitted"
    UNDER_REVIEW = "under_review"
    NEEDS_INFO = "needs_info"
    APPROVED = "approved"
    REJECTED = "rejected"
    WITHDRAWN = "withdrawn"


class Program(StrEnum):
    RESIDENCY = "residency"  # tech-park resident status (tax benefits)
    ACCELERATOR = "accelerator"
    GRANT = "grant"
    COWORKING = "coworking"


class PaymentStatus(StrEnum):
    PENDING = "pending"
    PAID = "paid"
    FAILED = "failed"
    REFUNDED = "refunded"


class TicketPriority(StrEnum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"


class TicketCategory(StrEnum):
    QUESTION = "question"
    TECHNICAL = "technical"
    DOCUMENTS = "documents"
    PAYMENT = "payment"
    COMPLAINT = "complaint"
    OTHER = "other"


class TicketStatus(StrEnum):
    OPEN = "open"
    IN_PROGRESS = "in_progress"
    CLOSED = "closed"


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", from_attributes=True)


class Participant(_Record):
    id: str = Field(pattern=PARTICIPANT_ID_RE)
    full_name: str
    company: str
    bin: str = Field(pattern=r"^\d{12}$", description="company BIN (synthetic)")
    iin: str = Field(pattern=r"^\d{12}$", description="contact person IIN, checksum-valid")
    email: str
    phone: str = Field(description="+7 7XX XXX XX XX normalised to +77XXXXXXXXX")
    preferred_lang: Language
    telegram_id: int | None = None
    created_at: dt.datetime


class ParticipantPublic(_Record):
    """PII-free participant view returned by the ``search_participant`` MCP tool."""

    id: str = Field(pattern=PARTICIPANT_ID_RE)
    full_name: str
    company: str
    preferred_lang: Language


class Application(_Record):
    id: str = Field(pattern=APPLICATION_ID_RE)
    participant_id: str = Field(pattern=PARTICIPANT_ID_RE)
    program: Program
    status: ApplicationStatus
    status_comment: str | None = None  # e.g. which document is missing for needs_info
    created_at: dt.datetime
    updated_at: dt.datetime


class Payment(_Record):
    id: str = Field(pattern=PAYMENT_ID_RE)
    application_id: str = Field(pattern=APPLICATION_ID_RE)
    amount_kzt: int = Field(ge=0)
    status: PaymentStatus
    created_at: dt.datetime
    paid_at: dt.datetime | None = None


class Slot(_Record):
    id: str = Field(pattern=SLOT_ID_RE)
    date: dt.date
    time: dt.time
    consultant: str
    topic: str = "consultation"
    participant_id: str | None = None  # None == free

    @property
    def is_free(self) -> bool:
        return self.participant_id is None


class Ticket(_Record):
    id: str = Field(pattern=TICKET_ID_RE)
    participant_id: str | None = None
    subject: str
    description: str
    category: TicketCategory
    priority: TicketPriority
    status: TicketStatus = TicketStatus.OPEN
    conversation_id: str | None = None
    created_at: dt.datetime
