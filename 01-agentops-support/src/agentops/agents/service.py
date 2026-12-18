"""ConversationService: one user turn = memory -> graph -> memory, wrapped in a turn span."""

from __future__ import annotations

import time
from typing import Any, Protocol

from opentelemetry import trace

from agentops.agents import prompts
from agentops.agents.deps import AgentDeps
from agentops.agents.graph import build_graph
from agentops.agents.nodes import BLOCKED_MARK
from agentops.core.lang import detect_language
from agentops.core.logging import get_logger
from agentops.core.telemetry import (
    ATTR_BLOCKED,
    ATTR_ESCALATED,
    ATTR_INTENT,
    ATTR_LANGUAGE,
    ATTR_PARTICIPANT_ID,
    ATTR_ROUTE,
    current_trace_id,
)
from agentops.core.types import (
    ConversationState,
    Escalation,
    EscalationReason,
    IncomingMessage,
    Language,
    LLMUsage,
    Message,
    Role,
    Route,
    TurnResult,
)
from agentops.llm.usage import usage_scope
from agentops.observability.spans import set_turn_totals, turn_span

log = get_logger(__name__)


class GraphRunner(Protocol):
    """The compiled LangGraph (``CompiledStateGraph``) or a test double."""

    async def ainvoke(self, input: Any, config: Any = None) -> Any: ...


class ConversationService:
    """Implements ``ConversationHandler`` for every channel adapter (the only implementation)."""

    def __init__(self, deps: AgentDeps, *, graph: GraphRunner | None = None) -> None:
        self.deps = deps
        # graph override lets channel/panel tests run the service without the real agents
        self.graph: GraphRunner = graph if graph is not None else build_graph(deps)

    async def handle(self, message: IncomingMessage) -> TurnResult:
        started = time.perf_counter()
        cid = message.conversation_id
        with turn_span(cid, message.channel.value) as span, usage_scope() as usage:
            if message.participant_id:
                span.set_attribute(ATTR_PARTICIPANT_ID, message.participant_id)
            trace_id = current_trace_id()

            handoff = await self._handoff(message)
            if handoff is not None:
                result = handoff.model_copy(update={"trace_id": trace_id})
            else:
                state = await self._run_graph(message, trace_id)
                await self._remember(message, state)
                result = self._to_result(message, state, trace_id)

            result = result.model_copy(
                update={
                    "usage": list(usage),
                    "latency_ms": round((time.perf_counter() - started) * 1000, 3),
                }
            )
            self._annotate(span, result, usage)
        self._log(message, result)
        return result

    # ------------------------------------------------------------------ steps

    async def _handoff(self, message: IncomingMessage) -> TurnResult | None:
        """While an operator owns the dialog the agent stays silent and only records input."""
        try:
            esc_id = await self.deps.escalation_sink.active_handoff(message.conversation_id)
        except Exception as exc:
            log.warning("active_handoff_failed", error=str(exc)[:200])
            return None
        if esc_id is None:
            return None
        masked = self.deps.masker.mask(message.text)
        await self._safe_append(message.conversation_id, Message(role=Role.USER, content=masked))
        lang = message.language_hint or detect_language(message.text)[0]
        return TurnResult(
            conversation_id=message.conversation_id,
            answer="",
            language=lang,
            escalated=True,
            escalation_id=esc_id,
            handoff=True,
        )

    async def _run_graph(self, message: IncomingMessage, trace_id: str | None) -> dict[str, Any]:
        memory = self.deps.memory
        cid = message.conversation_id
        try:
            history = await memory.get_window(cid, self.deps.settings.memory_window)
            summary = await memory.get_summary(cid)
        except Exception as exc:  # memory outage: answer without context
            log.warning("memory_read_failed", error=str(exc)[:200])
            history, summary = [], None
        state: ConversationState = {
            "conversation_id": cid,
            "channel": message.channel,
            "user_id": message.user_id,
            "participant_id": message.participant_id,
            "user_text": message.text,
            "history": history,
            "summary": summary,
            "trace_id": trace_id,
            "errors": [],
            "tool_calls": [],
            "tool_results": [],
            "pending_tool_calls": [],
            "citations": [],
            "escalated": False,
            "needs_escalation": False,
        }
        if message.language_hint is not None:
            state["language"] = message.language_hint
        try:
            out: dict[str, Any] = dict(await self.graph.ainvoke(state))
            return out
        except Exception as exc:  # last-resort guard: nodes are designed not to raise
            log.error("graph_failed", error=str(exc)[:300])
            return await self._fallback(message, state, exc)

    async def _fallback(
        self, message: IncomingMessage, state: ConversationState, exc: Exception
    ) -> dict[str, Any]:
        masked = self.deps.masker.mask(message.text)
        lang = message.language_hint or detect_language(message.text)[0]
        out: dict[str, Any] = {
            **state,
            "masked_text": masked,
            "language": lang,
            "errors": [f"graph: {type(exc).__name__}"],
            "escalation_reason": EscalationReason.TOOL_ERROR,
            "route": Route.ESCALATION,
        }
        try:
            esc = Escalation(
                conversation_id=message.conversation_id,
                channel=message.channel,
                participant_id=message.participant_id,
                reason=EscalationReason.TOOL_ERROR,
                language=lang,
                summary=masked,
                user_message=masked,
                trace_id=state.get("trace_id"),
            )
            esc_id = await self.deps.escalation_sink.submit(esc)
            out.update(
                answer=prompts.ESCALATION_ACK[lang],
                escalated=True,
                escalation=esc.model_copy(update={"id": esc_id}),
            )
        except Exception as sink_exc:
            log.error("fallback_escalation_failed", error=str(sink_exc)[:200])
            out.update(answer=prompts.ESCALATION_FAILED[lang], escalated=False, escalation=None)
        return out

    async def _remember(self, message: IncomingMessage, state: dict[str, Any]) -> None:
        cid = message.conversation_id
        masked = state.get("masked_text") or self.deps.masker.mask(message.text)
        blocked = bool(state.get("blocked"))
        # blocked inputs are kept for the operator but tagged so they never reach the LLM again
        user_msg = Message(role=Role.USER, content=masked, name=BLOCKED_MARK if blocked else None)
        await self._safe_append(cid, user_msg)
        answer = state.get("answer") or ""
        if not blocked and answer:
            await self._safe_append(cid, Message(role=Role.ASSISTANT, content=answer))
        summarizer = self.deps.summarizer
        if summarizer is not None:
            try:
                await summarizer.maybe_summarize(cid)
            except Exception as exc:
                log.warning("summarize_failed", error=str(exc)[:200])

    async def _safe_append(self, cid: str, msg: Message) -> None:
        try:
            await self.deps.memory.append(cid, msg)
        except Exception as exc:
            log.warning("memory_append_failed", error=str(exc)[:200])

    # ------------------------------------------------------------------ result

    @staticmethod
    def _to_result(
        message: IncomingMessage, state: dict[str, Any], trace_id: str | None
    ) -> TurnResult:
        escalation: Escalation | None = state.get("escalation")
        escalated = bool(state.get("escalated")) and escalation is not None
        lang: Language = state.get("language") or Language.RU
        return TurnResult(
            conversation_id=message.conversation_id,
            answer=state.get("answer") or "",
            language=lang,
            intent=state.get("intent"),
            confidence=float(state.get("confidence", 0.0) or 0.0),
            citations=list(state.get("citations") or []),
            retrieved_ids=[c.article_id for c in state.get("retrieved") or []],
            tool_calls=list(state.get("tool_calls") or []),
            tool_results=list(state.get("tool_results") or []),
            escalated=escalated,
            escalation_id=escalation.id if escalation is not None else None,
            escalation_reason=state.get("escalation_reason") if escalated else None,
            route=state.get("route"),
            blocked=bool(state.get("blocked")),
            trace_id=trace_id,
        )

    @staticmethod
    def _annotate(span: trace.Span, result: TurnResult, usage: list[LLMUsage]) -> None:
        span.set_attribute(ATTR_LANGUAGE, result.language.value)
        span.set_attribute(ATTR_ESCALATED, result.escalated)
        span.set_attribute(ATTR_BLOCKED, result.blocked)
        if result.intent is not None:
            span.set_attribute(ATTR_INTENT, result.intent.value)
        if result.route is not None:
            span.set_attribute(ATTR_ROUTE, result.route.value)
        set_turn_totals(span, usage, tool_calls=len(result.tool_calls))

    def _log(self, message: IncomingMessage, result: TurnResult) -> None:
        log.info(
            "turn_completed",
            conversation_id=message.conversation_id,
            channel=message.channel.value,
            masked_text=self.deps.masker.mask(message.text),
            intent=result.intent.value if result.intent else None,
            route=result.route.value if result.route else None,
            language=result.language.value,
            escalated=result.escalated,
            blocked=result.blocked,
            handoff=result.handoff,
            tool_calls=[c.name for c in result.tool_calls],
            tokens=sum(u.total_tokens for u in result.usage),
            cost_usd=round(sum(u.cost_usd for u in result.usage), 8),
            latency_ms=result.latency_ms,
            trace_id=result.trace_id,
        )
