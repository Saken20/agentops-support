"""Pydantic models exposed by the panel (training examples, operator messages)."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from agentops.core.types import Channel, EscalationReason, Intent, Language, new_id, utcnow


class ContextMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: str
    content: str


class TrainingExample(BaseModel):
    """One operator decision on an agent draft.

    ``edited`` rows are (draft -> correction) pairs usable for SFT/DPO; ``approved`` rows
    are positive examples of drafts that needed no change.
    """

    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=lambda: new_id("tex_"))
    kind: Literal["edited", "approved"]
    escalation_id: str
    conversation_id: str
    language: Language
    intent: Intent | None = None
    reason: EscalationReason
    context: list[ContextMessage] = Field(default_factory=list)  # masked summary + window
    user_message: str = ""  # masked
    agent_draft: str | None = None
    operator_answer: str
    operator: str
    created_at: datetime = Field(default_factory=utcnow)


class OperatorMessage(BaseModel):
    """A message an operator sent to the user (polled by the web widget)."""

    model_config = ConfigDict(extra="forbid")

    id: int
    conversation_id: str
    channel: Channel
    text: str
    operator: str | None = None
    created_at: datetime
