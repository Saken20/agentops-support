"""Escalation queue, operator messages and training examples (SQLAlchemy async).

Implements ``core.protocols.EscalationSink`` so the agent graph can submit escalations
without knowing about the panel.
"""

from __future__ import annotations

import asyncio
import builtins
from collections.abc import Iterable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Literal

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from agentops.core.logging import get_logger
from agentops.core.protocols import PIIMasker
from agentops.core.types import (
    Channel,
    Escalation,
    EscalationReason,
    EscalationStatus,
    Intent,
    Language,
    ToolCall,
    utcnow,
)
from agentops.guardrails.pii import RegexPIIMasker
from agentops.panel.models import EscalationRow, OperatorMessageRow, PanelBase, TrainingExampleRow
from agentops.panel.schemas import ContextMessage, OperatorMessage, TrainingExample

log = get_logger(__name__)

# statuses from which an operator may still answer
_ANSWERABLE = frozenset({EscalationStatus.PENDING, EscalationStatus.TAKEN_OVER})


class EscalationNotFoundError(LookupError):
    pass


class EscalationStateError(ValueError):
    """Requested transition is not allowed from the escalation's current status."""


async def init_panel_db(engine: AsyncEngine) -> None:
    async with engine.begin() as conn:
        await conn.run_sync(PanelBase.metadata.create_all)


def _to_escalation(row: EscalationRow) -> Escalation:
    return Escalation(
        id=row.id,
        conversation_id=row.conversation_id,
        channel=Channel(row.channel),
        participant_id=row.participant_id,
        reason=EscalationReason(row.reason),
        language=Language(row.language),
        intent=Intent(row.intent) if row.intent else None,
        summary=row.summary,
        suggested_answer=row.suggested_answer,
        user_message=row.user_message,
        pending_tool_calls=[ToolCall.model_validate(c) for c in row.pending_tool_calls or []],
        confidence=row.confidence,
        status=EscalationStatus(row.status),
        trace_id=row.trace_id,
        created_at=row.created_at,
    )


def _to_operator_message(row: OperatorMessageRow) -> OperatorMessage:
    return OperatorMessage(
        id=row.id,
        conversation_id=row.conversation_id,
        channel=Channel(row.channel),
        text=row.text,
        operator=row.operator,
        created_at=row.created_at,
    )


class EscalationStore:
    """Persistence for the operator workflow. Every method opens its own short session."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        training_path: Path,
        masker: PIIMasker | None = None,
    ) -> None:
        self._sessions = session_factory
        self.training_path = training_path
        # training data may go to an external fine-tuning provider: never store raw PII
        self.masker: PIIMasker = masker or RegexPIIMasker()

    # ------------------------------------------------------------------ EscalationSink

    async def submit(self, escalation: Escalation) -> str:
        now = utcnow()
        row = EscalationRow(
            id=escalation.id,
            conversation_id=escalation.conversation_id,
            channel=escalation.channel.value,
            participant_id=escalation.participant_id,
            reason=escalation.reason.value,
            language=escalation.language.value,
            intent=escalation.intent.value if escalation.intent else None,
            summary=escalation.summary,
            suggested_answer=escalation.suggested_answer,
            user_message=escalation.user_message,
            pending_tool_calls=[c.model_dump(mode="json") for c in escalation.pending_tool_calls],
            confidence=escalation.confidence,
            status=escalation.status.value,
            trace_id=escalation.trace_id,
            created_at=escalation.created_at,
            updated_at=now,
        )
        async with self._sessions.begin() as session:
            session.add(row)
        log.info(
            "escalation_submitted",
            escalation_id=escalation.id,
            conversation_id=escalation.conversation_id,
            reason=escalation.reason.value,
        )
        return escalation.id

    async def active_handoff(self, conversation_id: str) -> str | None:
        stmt = (
            select(EscalationRow.id)
            .where(
                EscalationRow.conversation_id == conversation_id,
                EscalationRow.status == EscalationStatus.TAKEN_OVER.value,
            )
            .order_by(EscalationRow.updated_at.desc())
            .limit(1)
        )
        async with self._sessions() as session:
            return (await session.execute(stmt)).scalar_one_or_none()

    # ------------------------------------------------------------------ queries

    async def list(
        self, status: EscalationStatus | None = EscalationStatus.PENDING, *, limit: int = 100
    ) -> builtins.list[Escalation]:
        """Escalations with ``status`` (None = all), oldest first so the queue is FIFO."""
        stmt = select(EscalationRow).order_by(EscalationRow.created_at).limit(limit)
        if status is not None:
            stmt = stmt.where(EscalationRow.status == status.value)
        async with self._sessions() as session:
            rows = (await session.execute(stmt)).scalars().all()
        return [_to_escalation(r) for r in rows]

    async def list_statuses(
        self, statuses: Iterable[EscalationStatus], *, limit: int = 100
    ) -> builtins.list[Escalation]:
        values = [s.value for s in statuses]
        stmt = (
            select(EscalationRow)
            .where(EscalationRow.status.in_(values))
            .order_by(EscalationRow.created_at)
            .limit(limit)
        )
        async with self._sessions() as session:
            rows = (await session.execute(stmt)).scalars().all()
        return [_to_escalation(r) for r in rows]

    async def counts(self) -> dict[EscalationStatus, int]:
        stmt = select(EscalationRow.status, func.count()).group_by(EscalationRow.status)
        async with self._sessions() as session:
            rows = (await session.execute(stmt)).all()
        result = dict.fromkeys(EscalationStatus, 0)
        for status, n in rows:
            result[EscalationStatus(status)] = int(n)
        return result

    async def get(self, escalation_id: str) -> Escalation | None:
        async with self._sessions() as session:
            row = await session.get(EscalationRow, escalation_id)
            return _to_escalation(row) if row is not None else None

    async def get_operator(self, escalation_id: str) -> str | None:
        async with self._sessions() as session:
            row = await session.get(EscalationRow, escalation_id)
            return row.operator if row is not None else None

    # ------------------------------------------------------------------ transitions

    async def _transition(
        self,
        escalation_id: str,
        *,
        allowed: frozenset[EscalationStatus],
        new_status: EscalationStatus,
        operator: str | None = None,
        final_answer: str | None = None,
    ) -> Escalation:
        async with self._sessions.begin() as session:
            row = await session.get(EscalationRow, escalation_id, with_for_update=True)
            if row is None:
                raise EscalationNotFoundError(escalation_id)
            current = EscalationStatus(row.status)
            if current not in allowed:
                raise EscalationStateError(
                    f"cannot move escalation {escalation_id} from {current} to {new_status}"
                )
            row.status = new_status.value
            row.updated_at = utcnow()
            if operator is not None:
                row.operator = operator
            if final_answer is not None:
                row.final_answer = final_answer
            esc = _to_escalation(row)
        log.info(
            "escalation_status_changed",
            escalation_id=escalation_id,
            status=new_status.value,
            operator=operator,
        )
        return esc

    async def approve(
        self,
        escalation_id: str,
        operator: str,
        *,
        context: Sequence[ContextMessage | dict[str, str]] | None = None,
        answer: str | None = None,
    ) -> TrainingExample:
        """Operator sent the agent draft as-is; saved as a positive training example."""
        esc = await self.get(escalation_id)
        if esc is None:
            raise EscalationNotFoundError(escalation_id)
        text = answer if answer is not None else esc.suggested_answer
        if not text:
            raise EscalationStateError(f"escalation {escalation_id} has no draft to approve")
        await self._transition(
            escalation_id,
            allowed=_ANSWERABLE,
            new_status=EscalationStatus.APPROVED,
            operator=operator,
            final_answer=text,
        )
        return await self._save_example(esc, "approved", operator, text, context)

    async def edit(
        self,
        escalation_id: str,
        operator: str,
        text: str,
        *,
        context: Sequence[ContextMessage | dict[str, str]] | None = None,
    ) -> TrainingExample:
        """Operator corrected the draft: (draft -> correction) pair for SFT/DPO."""
        if not text.strip():
            raise EscalationStateError("edited answer is empty")
        esc = await self._transition(
            escalation_id,
            allowed=_ANSWERABLE,
            new_status=EscalationStatus.EDITED,
            operator=operator,
            final_answer=text,
        )
        return await self._save_example(esc, "edited", operator, text, context)

    async def reject(self, escalation_id: str, operator: str, text: str) -> Escalation:
        """Operator declined the request; pending tool calls never run."""
        return await self._transition(
            escalation_id,
            allowed=_ANSWERABLE,
            new_status=EscalationStatus.REJECTED,
            operator=operator,
            final_answer=text,
        )

    async def take_over(self, escalation_id: str, operator: str) -> Escalation:
        return await self._transition(
            escalation_id,
            allowed=frozenset({EscalationStatus.PENDING, EscalationStatus.TAKEN_OVER}),
            new_status=EscalationStatus.TAKEN_OVER,
            operator=operator,
        )

    async def close(self, escalation_id: str) -> Escalation:
        """Ends any handoff; allowed from every status (idempotent)."""
        return await self._transition(
            escalation_id,
            allowed=frozenset(EscalationStatus),
            new_status=EscalationStatus.CLOSED,
        )

    # ------------------------------------------------------------------ training examples

    async def _save_example(
        self,
        esc: Escalation,
        kind: Literal["edited", "approved"],
        operator: str,
        text: str,
        context: Sequence[ContextMessage | dict[str, str]] | None,
    ) -> TrainingExample:
        ctx = [c if isinstance(c, ContextMessage) else ContextMessage(**c) for c in context or []]
        if esc.summary and not any(c.role == "system" for c in ctx):
            ctx.insert(0, ContextMessage(role="system", content=f"Summary: {esc.summary}"))
        example = TrainingExample(
            kind=kind,
            escalation_id=esc.id,
            conversation_id=esc.conversation_id,
            language=esc.language,
            intent=esc.intent,
            reason=esc.reason,
            context=ctx,
            user_message=self.masker.mask(esc.user_message),
            agent_draft=self.masker.mask(esc.suggested_answer) if esc.suggested_answer else None,
            operator_answer=self.masker.mask(text),
            operator=operator,
        )
        async with self._sessions.begin() as session:
            session.add(
                TrainingExampleRow(
                    id=example.id,
                    kind=example.kind,
                    escalation_id=example.escalation_id,
                    conversation_id=example.conversation_id,
                    language=example.language.value,
                    intent=example.intent.value if example.intent else None,
                    reason=example.reason.value,
                    context=[c.model_dump() for c in example.context],
                    user_message=example.user_message,
                    agent_draft=example.agent_draft,
                    operator_answer=example.operator_answer,
                    operator=example.operator,
                    created_at=example.created_at,
                )
            )
        await asyncio.to_thread(self._append_jsonl, example)
        log.info("training_example_saved", example_id=example.id, kind=kind)
        return example

    def _append_jsonl(self, example: TrainingExample) -> None:
        self.training_path.parent.mkdir(parents=True, exist_ok=True)
        with self.training_path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(example.model_dump_json() + "\n")

    async def list_training_examples(
        self, kind: Literal["edited", "approved"] | None = None
    ) -> builtins.list[TrainingExample]:
        stmt = select(TrainingExampleRow).order_by(TrainingExampleRow.created_at)
        if kind is not None:
            stmt = stmt.where(TrainingExampleRow.kind == kind)
        async with self._sessions() as session:
            rows = (await session.execute(stmt)).scalars().all()
        return [
            TrainingExample(
                id=r.id,
                kind="edited" if r.kind == "edited" else "approved",
                escalation_id=r.escalation_id,
                conversation_id=r.conversation_id,
                language=Language(r.language),
                intent=Intent(r.intent) if r.intent else None,
                reason=EscalationReason(r.reason),
                context=[ContextMessage(**c) for c in r.context or []],
                user_message=r.user_message,
                agent_draft=r.agent_draft,
                operator_answer=r.operator_answer,
                operator=r.operator,
                created_at=r.created_at,
            )
            for r in rows
        ]

    # ------------------------------------------------------------------ operator messages

    async def add_operator_message(
        self, conversation_id: str, channel: Channel, text: str, operator: str | None = None
    ) -> OperatorMessage:
        row = OperatorMessageRow(
            conversation_id=conversation_id,
            channel=channel.value,
            text=text,
            operator=operator,
            created_at=utcnow(),
        )
        async with self._sessions.begin() as session:
            session.add(row)
            await session.flush()
            msg = _to_operator_message(row)
        return msg

    async def list_operator_messages(
        self, conversation_id: str, *, after: datetime | None = None, limit: int = 50
    ) -> builtins.list[OperatorMessage]:
        stmt = (
            select(OperatorMessageRow)
            .where(OperatorMessageRow.conversation_id == conversation_id)
            .order_by(OperatorMessageRow.created_at, OperatorMessageRow.id)
            .limit(limit)
        )
        if after is not None:
            stmt = stmt.where(OperatorMessageRow.created_at > after)
        async with self._sessions() as session:
            rows = (await session.execute(stmt)).scalars().all()
        return [_to_operator_message(r) for r in rows]
