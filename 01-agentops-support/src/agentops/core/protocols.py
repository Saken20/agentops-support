"""Structural interfaces between modules.

Every cross-module dependency goes through one of these Protocols so that each
component can be swapped for a fake in tests (FakeLLM, in-memory MCP, fakeredis...).
All I/O methods are async.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel

from agentops.core.types import (
    Channel,
    Escalation,
    IncomingMessage,
    InjectionVerdict,
    Language,
    LLMResponse,
    Message,
    PIIMatch,
    PolicyDecision,
    RetrievedChunk,
    ToolCall,
    ToolCaller,
    ToolResult,
    ToolSpec,
    TurnResult,
)

T = TypeVar("T", bound=BaseModel)

ChatInput = Sequence[Message] | Sequence[dict[str, str]]


@runtime_checkable
class LLMClient(Protocol):
    """OpenAI-compatible chat + embeddings. Implemented by OpenAICompatLLM and FakeLLM."""

    model: str

    async def chat(
        self,
        messages: ChatInput,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
        tag: str = "",
    ) -> LLMResponse:
        """Plain completion. ``tag`` names the caller (e.g. "router") for spans/metrics."""
        ...

    async def chat_structured(
        self,
        messages: ChatInput,
        schema: type[T],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        retries: int = 1,
        tag: str = "",
    ) -> tuple[T, LLMResponse]:
        """JSON-mode completion validated into ``schema``; repairs up to ``retries`` times.

        Raises LLMStructuredOutputError if still invalid. The returned LLMResponse
        carries usage summed over all attempts.
        """
        ...

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embedding vectors. Raises EmbeddingsUnavailableError if no model configured."""
        ...


@runtime_checkable
class Retriever(Protocol):
    async def search(
        self, query: str, *, lang: Language | None = None, k: int = 4
    ) -> list[RetrievedChunk]:
        """Top-k chunks, best first. ``lang`` boosts (not filters) same-language articles."""
        ...


@runtime_checkable
class CRMToolClient(Protocol):
    """MCP client facade. The agent never touches the CRM DB directly."""

    async def list_tools(self) -> list[ToolSpec]: ...

    async def call_tool(self, call: ToolCall, *, caller: ToolCaller | None = None) -> ToolResult:
        """Execute ``call`` via MCP for ``caller``. Never raises on tool errors: ok=False."""
        ...


@runtime_checkable
class MemoryStore(Protocol):
    """Per-conversation memory: short window of recent messages + rolling summary."""

    async def append(self, conversation_id: str, message: Message) -> None: ...

    async def get_window(self, conversation_id: str, n: int | None = None) -> list[Message]:
        """Last ``n`` messages (default settings.memory_window), oldest first."""
        ...

    async def get_summary(self, conversation_id: str) -> str | None: ...

    async def set_summary(self, conversation_id: str, summary: str) -> None: ...

    async def count(self, conversation_id: str) -> int:
        """Total messages ever appended (used to decide when to re-summarise)."""
        ...

    async def clear(self, conversation_id: str) -> None: ...


@runtime_checkable
class Summarizer(Protocol):
    """Rolling summary of long dialogs (memory.ConversationSummarizer)."""

    async def maybe_summarize(self, conversation_id: str) -> str | None:
        """Re-summarise when the message count crossed a threshold; returns the new summary."""
        ...


@runtime_checkable
class PIIMasker(Protocol):
    def find(self, text: str) -> list[PIIMatch]: ...

    def mask(self, text: str) -> str:
        """Replace each PII span with a placeholder like ``[IIN]``, ``[PHONE]``."""
        ...


@runtime_checkable
class InjectionDetector(Protocol):
    async def detect(self, text: str, *, lang: Language | None = None) -> InjectionVerdict: ...


@runtime_checkable
class ActionPolicy(Protocol):
    def check(self, call: ToolCall, *, context: dict[str, Any] | None = None) -> PolicyDecision:
        """ALLOW safe tools, REQUIRE_APPROVAL for dangerous ones, DENY malformed/unknown."""
        ...


@runtime_checkable
class EscalationSink(Protocol):
    """Where escalations go (operator panel store)."""

    async def submit(self, escalation: Escalation) -> str:
        """Persist and return the escalation id."""
        ...

    async def active_handoff(self, conversation_id: str) -> str | None:
        """Escalation id if an operator has taken this dialog over (status TAKEN_OVER), else None.

        ConversationService checks it first: while a handoff is active the agent stays silent.
        """
        ...


@runtime_checkable
class ConversationHandler(Protocol):
    """Implemented by agents.service.ConversationService; used by every channel adapter."""

    async def handle(self, message: IncomingMessage) -> TurnResult: ...


@runtime_checkable
class OutboundMessenger(Protocol):
    """Delivers operator-approved answers back to the user's channel."""

    async def send(self, *, conversation_id: str, channel: Channel, text: str) -> None: ...
