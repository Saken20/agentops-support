"""Request/response bodies of the public JSON API."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from agentops.core.types import Escalation, Language, ToolResult, TurnResult
from agentops.panel.schemas import TrainingExample

MAX_TEXT_CHARS = 4000


class ChatRequest(BaseModel):
    """Public web chat turn. Conversation and identity come from the server-issued token."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    # omitted on the first turn: the server starts a conversation and returns a token
    conversation_token: str | None = Field(default=None, max_length=512)
    # demo login (WEB_DEMO_LOGIN=true only), honoured on the first turn and bound to the token
    participant_id: str | None = Field(default=None, pattern=r"^PRT-\d{5}$")
    # UI language chosen in the widget; the agent still detects the message language
    language: Language | None = None


class ChatResponse(TurnResult):
    conversation_token: str


class HealthResponse(BaseModel):
    status: str
    version: str
    llm_provider: str
    llm_model: str
    env: str


class OperatorTextRequest(BaseModel):
    """Operator identity is the authenticated login, never a body field."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)


class OperatorRejectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(default="", max_length=MAX_TEXT_CHARS)


class OperatorActionResponse(BaseModel):
    escalation: Escalation
    sent_text: str | None = None
    tool_results: list[ToolResult] = Field(default_factory=list)
    training_example: TrainingExample | None = None
