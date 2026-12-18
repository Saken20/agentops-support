"""CRM tool catalogue: names, argument schemas, danger flags.

Single source of truth shared by the MCP server (tool signatures), the ops agent
(LLM tool-selection schema), the action policy and the evals (expected_args).
"""

from __future__ import annotations

import datetime as dt
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from agentops.core.domain import (
    APPLICATION_ID_RE,
    PARTICIPANT_ID_RE,
    PAYMENT_ID_RE,
    SLOT_ID_RE,
    TicketCategory,
    TicketPriority,
)


class ToolName(StrEnum):
    GET_APPLICATION_STATUS = "get_application_status"
    CREATE_TICKET = "create_ticket"
    BOOK_SLOT = "book_slot"
    LIST_FREE_SLOTS = "list_free_slots"
    SEARCH_PARTICIPANT = "search_participant"
    CHECK_PAYMENT_STATUS = "check_payment_status"
    # dangerous: blocked by ActionPolicy until an operator approves
    CREATE_PAYMENT = "create_payment"
    DELETE_APPLICATION = "delete_application"


DANGEROUS_TOOLS: frozenset[ToolName] = frozenset(
    {ToolName.CREATE_PAYMENT, ToolName.DELETE_APPLICATION}
)


class ToolErrorCode(StrEnum):
    """Stable error codes: MCP server raises ``ToolError(f"{code}: {detail}")``,
    the client parses the prefix into ``ToolResult.error_code``."""

    NOT_FOUND = "not_found"
    CONFLICT = "conflict"  # e.g. slot already booked / no free slot on that date
    INVALID_ARGS = "invalid_args"
    APPROVAL_REQUIRED = "approval_required"
    DENIED = "denied"  # ActionPolicy DENY / crm-mcp refused the caller (identity, login)
    UNKNOWN_TOOL = "unknown_tool"
    TRANSPORT = "transport"  # MCP connection failure
    INTERNAL = "internal"


def _exactly_one(model: BaseModel, *fields: str) -> None:
    given = [f for f in fields if getattr(model, f) is not None]
    if len(given) != 1:
        raise ValueError(f"exactly one of {', '.join(fields)} is required, got {given or 'none'}")


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GetApplicationStatusArgs(_Args):
    """Exactly one of application_id / participant_id. participant_id -> latest application."""

    application_id: str | None = Field(default=None, pattern=APPLICATION_ID_RE)
    participant_id: str | None = Field(default=None, pattern=PARTICIPANT_ID_RE)

    @model_validator(mode="after")
    def _one_key(self) -> GetApplicationStatusArgs:
        _exactly_one(self, "application_id", "participant_id")
        return self


class CreateTicketArgs(_Args):
    subject: str = Field(min_length=3, max_length=200)
    description: str = Field(min_length=3)
    category: TicketCategory = TicketCategory.QUESTION
    priority: TicketPriority = TicketPriority.NORMAL
    participant_id: str | None = Field(default=None, pattern=PARTICIPANT_ID_RE)
    conversation_id: str | None = None


class BookSlotArgs(_Args):
    """Either a concrete slot_id, or date (+ optional time) to take the first free slot."""

    participant_id: str = Field(pattern=PARTICIPANT_ID_RE)
    slot_id: str | None = Field(default=None, pattern=SLOT_ID_RE)
    date: dt.date | None = None
    time: dt.time | None = None
    topic: str = "consultation"

    @model_validator(mode="after")
    def _slot_or_date(self) -> BookSlotArgs:
        # no date at all -> the agent should call list_free_slots instead
        if self.slot_id is None and self.date is None:
            raise ValueError("slot_id or date is required")
        return self


class ListFreeSlotsArgs(_Args):
    date_from: dt.date | None = None
    date_to: dt.date | None = None
    limit: int = Field(default=5, ge=1, le=50)


class SearchParticipantArgs(_Args):
    """Free-text search over name / company / email / phone / BIN / IIN."""

    query: str = Field(min_length=2)
    limit: int = Field(default=5, ge=1, le=20)


class CheckPaymentStatusArgs(_Args):
    """Exactly one of payment_id / application_id / participant_id (-> latest application)."""

    payment_id: str | None = Field(default=None, pattern=PAYMENT_ID_RE)
    application_id: str | None = Field(default=None, pattern=APPLICATION_ID_RE)
    participant_id: str | None = Field(default=None, pattern=PARTICIPANT_ID_RE)

    @model_validator(mode="after")
    def _one_key(self) -> CheckPaymentStatusArgs:
        _exactly_one(self, "payment_id", "application_id", "participant_id")
        return self


class CreatePaymentArgs(_Args):
    application_id: str = Field(pattern=APPLICATION_ID_RE)
    amount_kzt: int = Field(gt=0)


class DeleteApplicationArgs(_Args):
    application_id: str = Field(pattern=APPLICATION_ID_RE)
    reason: str = ""


TOOL_ARGS: dict[ToolName, type[BaseModel]] = {
    ToolName.GET_APPLICATION_STATUS: GetApplicationStatusArgs,
    ToolName.CREATE_TICKET: CreateTicketArgs,
    ToolName.BOOK_SLOT: BookSlotArgs,
    ToolName.LIST_FREE_SLOTS: ListFreeSlotsArgs,
    ToolName.SEARCH_PARTICIPANT: SearchParticipantArgs,
    ToolName.CHECK_PAYMENT_STATUS: CheckPaymentStatusArgs,
    ToolName.CREATE_PAYMENT: CreatePaymentArgs,
    ToolName.DELETE_APPLICATION: DeleteApplicationArgs,
}

# Args compared by evals for tool-call accuracy. Free text (subject, description) and
# judgement calls (ticket category/priority) are not scored.
EVAL_KEY_ARGS: dict[ToolName, tuple[str, ...]] = {
    ToolName.GET_APPLICATION_STATUS: ("application_id", "participant_id"),
    ToolName.CREATE_TICKET: ("participant_id",),
    ToolName.BOOK_SLOT: ("participant_id", "slot_id", "date", "time"),
    ToolName.LIST_FREE_SLOTS: ("date_from", "date_to"),
    ToolName.SEARCH_PARTICIPANT: ("query",),
    ToolName.CHECK_PAYMENT_STATUS: ("payment_id", "application_id", "participant_id"),
    ToolName.CREATE_PAYMENT: ("application_id", "amount_kzt"),
    ToolName.DELETE_APPLICATION: ("application_id",),
}


# Tools whose args carry the caller's identity: the ops agent fills participant_id from the
# channel identity when the LLM omitted it; ActionPolicy denies a different participant_id.
IDENTITY_ARG_TOOLS: frozenset[ToolName] = frozenset(
    {
        ToolName.GET_APPLICATION_STATUS,
        ToolName.CHECK_PAYMENT_STATUS,
        ToolName.BOOK_SLOT,
        ToolName.CREATE_TICKET,
    }
)


# Tools that read or change a participant's own records: end users must be logged in and
# the crm-mcp server only returns / touches records owned by the calling participant.
RECORD_TOOLS: frozenset[ToolName] = frozenset(
    {
        ToolName.GET_APPLICATION_STATUS,
        ToolName.CHECK_PAYMENT_STATUS,
        ToolName.BOOK_SLOT,
        ToolName.CREATE_PAYMENT,
        ToolName.DELETE_APPLICATION,
    }
)

# MCP request ``_meta`` keys: who the call acts for, and the operator's approval token.
META_CALLER = "agentops/caller"
META_APPROVAL = "agentops/approval"


def canonical_args(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Args as the server sees them (validated, JSON types, no Nones); raw args if invalid."""
    try:
        model = TOOL_ARGS[ToolName(name)].model_validate(args)
    except (ValueError, ValidationError):
        return {k: v for k, v in args.items() if v is not None}
    dumped: dict[str, Any] = model.model_dump(mode="json", exclude_none=True)
    return dumped


def is_dangerous(name: str) -> bool:
    return name in {t.value for t in DANGEROUS_TOOLS}


def split_tool_error(message: str) -> tuple[str, str]:
    """``"not_found: APP-000999"`` -> ``("not_found", "APP-000999")``; else ``internal``."""
    code, sep, detail = message.partition(":")
    code = code.strip()
    if sep and code in {c.value for c in ToolErrorCode}:
        return code, detail.strip()
    return ToolErrorCode.INTERNAL.value, message.strip()
