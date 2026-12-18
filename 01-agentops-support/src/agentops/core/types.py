"""Shared domain types: enums, messages, agent decisions, turn results, graph state.

Everything here is pure data (Pydantic v2 / TypedDict) so every module can import it
without pulling in heavy dependencies.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, TypedDict

from pydantic import BaseModel, ConfigDict, Field


def new_id(prefix: str = "") -> str:
    """Short random id, e.g. ``new_id("tc_") -> "tc_3f9a1c2b7d4e"``."""
    return f"{prefix}{uuid.uuid4().hex[:12]}"


def utcnow() -> datetime:
    return datetime.now(UTC)


# --------------------------------------------------------------------------- enums


class Language(StrEnum):
    KK = "kk"
    RU = "ru"
    EN = "en"


class Intent(StrEnum):
    """Router intents.

    The task specifies 5 coarse intents; they map onto these fine-grained ones:

    =====================  =============================================
    task intent            Intent values
    =====================  =============================================
    FAQ                    ``faq``
    статус заявки          ``application_status``, ``payment_status``
    создание обращения     ``create_ticket``, ``book_slot``
    жалоба                 ``complaint``
    нерелевантное          ``irrelevant``
    (escalation trigger)   ``human_request`` ("позовите человека")
    =====================  =============================================

    Fine-grained intents let the router pick the right ops tool directly; evals
    report both fine and coarse accuracy via :data:`COARSE_INTENT`.
    """

    FAQ = "faq"
    APPLICATION_STATUS = "application_status"
    CREATE_TICKET = "create_ticket"
    COMPLAINT = "complaint"
    BOOK_SLOT = "book_slot"
    PAYMENT_STATUS = "payment_status"
    HUMAN_REQUEST = "human_request"
    IRRELEVANT = "irrelevant"


COARSE_INTENT: dict[Intent, str] = {
    Intent.FAQ: "faq",
    Intent.APPLICATION_STATUS: "status",
    Intent.PAYMENT_STATUS: "status",
    Intent.CREATE_TICKET: "create_request",
    Intent.BOOK_SLOT: "create_request",
    Intent.COMPLAINT: "complaint",
    Intent.HUMAN_REQUEST: "human_request",
    Intent.IRRELEVANT: "irrelevant",
}


class Route(StrEnum):
    """LangGraph node names the router can dispatch to."""

    FAQ_AGENT = "faq_agent"
    OPS_AGENT = "ops_agent"
    ESCALATION = "escalation"
    REFUSE = "refuse"


INTENT_ROUTE: dict[Intent, Route] = {
    Intent.FAQ: Route.FAQ_AGENT,
    Intent.APPLICATION_STATUS: Route.OPS_AGENT,
    Intent.PAYMENT_STATUS: Route.OPS_AGENT,
    Intent.CREATE_TICKET: Route.OPS_AGENT,
    Intent.BOOK_SLOT: Route.OPS_AGENT,
    Intent.COMPLAINT: Route.ESCALATION,
    Intent.HUMAN_REQUEST: Route.ESCALATION,
    Intent.IRRELEVANT: Route.REFUSE,
}


class Channel(StrEnum):
    WEB = "web"
    TELEGRAM = "telegram"
    API = "api"
    EVAL = "eval"


class Role(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class EscalationReason(StrEnum):
    LOW_CONFIDENCE = "low_confidence"
    COMPLAINT = "complaint"
    HUMAN_REQUEST = "human_request"
    APPROVAL_REQUIRED = "approval_required"  # dangerous tool needs a human
    INJECTION = "injection"  # reserved: blocked inputs end the turn without escalation
    TOOL_ERROR = "tool_error"
    NO_ANSWER = "no_answer"  # RAG found nothing relevant


class EscalationStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"  # operator sent agent draft as-is
    EDITED = "edited"  # operator corrected the draft -> training example
    TAKEN_OVER = "taken_over"  # operator continues the dialog manually
    REJECTED = "rejected"  # operator declined the request; pending tool calls never ran
    CLOSED = "closed"


class PolicyAction(StrEnum):
    ALLOW = "allow"
    REQUIRE_APPROVAL = "require_approval"
    DENY = "deny"


# --------------------------------------------------------------------------- messages


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", use_enum_values=False)


class Message(_Model):
    """One chat message. Also the unit stored in conversation memory."""

    role: Role
    content: str
    name: str | None = None  # tool name for role=tool
    created_at: datetime = Field(default_factory=utcnow)

    def to_openai(self) -> dict[str, str]:
        msg: dict[str, str] = {"role": self.role.value, "content": self.content}
        if self.name and self.role is Role.TOOL:
            msg["name"] = self.name
        return msg


class IncomingMessage(_Model):
    """Channel-agnostic user input handed to ConversationService."""

    conversation_id: str
    text: str
    channel: Channel = Channel.API
    user_id: str | None = None
    # CRM participant linked to this user (web login / telegram binding); None if anonymous.
    participant_id: str | None = None
    language_hint: Language | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


# --------------------------------------------------------------------------- retrieval


class Citation(_Model):
    article_id: str
    title: str
    lang: Language
    snippet: str | None = None
    score: float | None = None


class RetrievedChunk(_Model):
    """A KB passage returned by a Retriever (one chunk == one article for this KB)."""

    article_id: str
    group_id: str
    lang: Language
    title: str
    text: str
    score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None
    # calibrated [0, 1] query-article similarity (RRF score is rank-only, unusable as a gate);
    # faq_agent compares the top value to Settings.rag_min_relevance.
    relevance: float = 0.0

    def to_citation(self, snippet_chars: int = 200) -> Citation:
        return Citation(
            article_id=self.article_id,
            title=self.title,
            lang=self.lang,
            snippet=self.text[:snippet_chars],
            score=self.score,
        )


# --------------------------------------------------------------------------- tools


class ToolSpec(_Model):
    """Tool description as advertised by the MCP server."""

    name: str
    description: str = ""
    input_schema: dict[str, Any] = Field(default_factory=dict)
    dangerous: bool = False


class ToolCall(_Model):
    id: str = Field(default_factory=lambda: new_id("tc_"))
    name: str
    args: dict[str, Any] = Field(default_factory=dict)
    # set by ActionPolicy; True means it must not run until an operator approves.
    requires_approval: bool = False
    approved_by: str | None = None


class ToolCaller(_Model):
    """End user a CRM tool call acts for; crm-mcp scopes records to this participant.

    ``participant_id=None`` is an anonymous user. Passing no caller at all means a trusted
    back-office call (e.g. the Telegram identity resolver).
    """

    participant_id: str | None = None


class ToolResult(_Model):
    call_id: str
    name: str
    ok: bool
    data: Any = None
    error: str | None = None  # human-readable detail (PII-masked)
    # ToolErrorCode value (core.tools) so agents can pick a localized message
    error_code: str | None = None
    latency_ms: float = 0.0


class PolicyDecision(_Model):
    action: PolicyAction
    reason: str = ""  # machine-readable, e.g. "dangerous_tool", "invalid_args", "identity_mismatch"

    @property
    def allowed(self) -> bool:
        return self.action is PolicyAction.ALLOW


# --------------------------------------------------------------------------- guardrails


class PIIKind(StrEnum):
    IIN = "iin"
    PHONE = "phone"
    EMAIL = "email"
    CARD = "card"


class PIIMatch(_Model):
    kind: PIIKind
    start: int
    end: int
    value: str


class InjectionVerdict(_Model):
    is_injection: bool
    score: float = Field(ge=0.0, le=1.0)
    reasons: list[str] = Field(default_factory=list)
    detector: str = "heuristic"


# --------------------------------------------------------------------------- LLM accounting


class LLMUsage(_Model):
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class LLMResponse(_Model):
    content: str  # with <think> blocks already stripped
    usage: LLMUsage
    raw_content: str | None = None  # original text incl. reasoning, for debugging
    finish_reason: str | None = None


# --------------------------------------------------------------------------- agent outputs


class RouterDecision(_Model):
    """Structured output the router asks the LLM for."""

    intent: Intent
    language: Language
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str = ""


class AgentDecision(_Model):
    """What a worker node (faq/ops/escalation/refuse) produces for this turn."""

    answer: str
    confidence: float = Field(ge=0.0, le=1.0)
    citations: list[Citation] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_results: list[ToolResult] = Field(default_factory=list)
    needs_escalation: bool = False
    escalation_reason: EscalationReason | None = None


class Escalation(_Model):
    """Hand-off ticket for the operator panel."""

    id: str = Field(default_factory=lambda: new_id("esc_"))
    conversation_id: str
    channel: Channel = Channel.API
    participant_id: str | None = None
    reason: EscalationReason
    language: Language
    intent: Intent | None = None
    summary: str  # short dialog summary for the operator (PII-masked)
    suggested_answer: str | None = None  # agent draft the operator can approve/edit
    user_message: str = ""
    pending_tool_calls: list[ToolCall] = Field(default_factory=list)
    confidence: float | None = None
    status: EscalationStatus = EscalationStatus.PENDING
    trace_id: str | None = None
    created_at: datetime = Field(default_factory=utcnow)


class TurnResult(_Model):
    """Result of one user turn, returned by ConversationService to every channel."""

    conversation_id: str
    answer: str
    language: Language
    intent: Intent | None = None
    confidence: float = 0.0
    citations: list[Citation] = Field(default_factory=list)
    # KB articles the faq agent actually retrieved this turn (best first), for evals/debugging
    retrieved_ids: list[str] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_results: list[ToolResult] = Field(default_factory=list)
    escalated: bool = False
    escalation_id: str | None = None
    escalation_reason: EscalationReason | None = None
    route: Route | None = None
    blocked: bool = False  # True when guardrails refused the input
    # an operator has taken the dialog over: agent did not answer, answer == "" (send nothing)
    handoff: bool = False
    trace_id: str | None = None
    latency_ms: float = 0.0
    usage: list[LLMUsage] = Field(default_factory=list)


# --------------------------------------------------------------------------- graph state


class ConversationState(TypedDict, total=False):
    """LangGraph state. Nodes return partial dicts; keys are overwritten (no reducers).

    Lists are replaced wholesale, so a node that appends must return the full list.
    """

    # input
    conversation_id: str
    channel: Channel
    user_id: str | None
    participant_id: str | None
    user_text: str  # raw user text (never logged / sent outside as-is)
    masked_text: str  # PII-masked text, safe for logs and external LLMs
    language: Language
    language_confidence: float  # rule-based detector confidence; < threshold -> router LLM
    # memory
    history: list[Message]
    summary: str | None
    # guardrail pre-node
    blocked: bool
    injection: InjectionVerdict | None
    # router
    intent: Intent
    intent_confidence: float
    route: Route
    # workers
    retrieved: list[RetrievedChunk]
    decision: AgentDecision
    tool_calls: list[ToolCall]  # every proposed call, incl. ones awaiting approval
    tool_results: list[ToolResult]
    pending_tool_calls: list[ToolCall]  # requires_approval=True, handed to the operator
    needs_escalation: bool
    escalation_reason: EscalationReason | None
    # post-node / output
    answer: str
    citations: list[Citation]
    confidence: float
    escalated: bool
    escalation: Escalation | None
    trace_id: str | None
    usage: list[LLMUsage]
    errors: list[str]
