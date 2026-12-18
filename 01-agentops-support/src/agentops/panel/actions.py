"""Operator actions: approve / edit / reject / take over / reply / close.

Shared by the HTML panel and the JSON API. Each answer is delivered via the
``OutboundMessenger`` and appended to memory as ``assistant`` with ``name="operator"`` so
the agent keeps context after hand-back. Pending dangerous tool calls run only on
``approve``; ``edit`` and ``reject`` drop them.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from pydantic import ValidationError

from agentops.channels.outbound import ChannelMessenger
from agentops.channels.texts import (
    OPERATOR_JOINED,
    OPERATOR_LEFT,
    REQUEST_DECLINED,
    TOOL_DONE,
    TOOL_FAILED,
)
from agentops.core.approval import ApprovalSigner
from agentops.core.logging import get_logger
from agentops.core.protocols import (
    ActionPolicy,
    CRMToolClient,
    MemoryStore,
    OutboundMessenger,
    PIIMasker,
)
from agentops.core.tools import TOOL_ARGS, ToolName
from agentops.core.types import (
    Escalation,
    EscalationStatus,
    Language,
    Message,
    PolicyAction,
    Role,
    ToolCall,
    ToolCaller,
    ToolResult,
)
from agentops.panel.schemas import ContextMessage, TrainingExample
from agentops.panel.store import EscalationNotFoundError, EscalationStateError, EscalationStore

log = get_logger(__name__)

ResultRenderer = Callable[[ToolResult, Language], str]
OPERATOR_NAME = "operator"
_CONTEXT_WINDOW = 20


def default_result_renderer(result: ToolResult, lang: Language) -> str:
    """Generic line when agents.render is unavailable."""
    if result.ok:
        return f"{TOOL_DONE[lang]}: {result.name}"
    return f"{TOOL_FAILED[lang]}: {result.name} ({result.error_code or result.error or 'error'})"


def load_result_renderer() -> ResultRenderer:
    """``agents.render.render_tool_result`` if the agents package provides it."""
    try:
        from agentops.agents.render import render_tool_result
    except ImportError:
        return default_result_renderer
    renderer: ResultRenderer = render_tool_result
    return renderer


@dataclass
class OperatorOutcome:
    escalation: Escalation
    sent_text: str | None = None
    tool_results: list[ToolResult] = field(default_factory=list)
    example: TrainingExample | None = None


class OperatorService:
    def __init__(
        self,
        *,
        store: EscalationStore,
        memory: MemoryStore,
        messenger: OutboundMessenger,
        crm: CRMToolClient | None = None,
        masker: PIIMasker | None = None,
        renderer: ResultRenderer | None = None,
        signer: ApprovalSigner | None = None,
        policy: ActionPolicy | None = None,
    ) -> None:
        self.store = store
        self.memory = memory
        self.messenger = messenger
        self.crm = crm
        self.masker = masker
        self.renderer = renderer or default_result_renderer
        # signer: HMAC approval token crm-mcp verifies; None only in unit tests
        self.signer = signer
        self.policy = policy

    async def _require(self, escalation_id: str) -> Escalation:
        esc = await self.store.get(escalation_id)
        if esc is None:
            raise EscalationNotFoundError(escalation_id)
        return esc

    async def context(self, conversation_id: str) -> list[ContextMessage]:
        """Masked summary + recent window, as stored in memory."""
        ctx: list[ContextMessage] = []
        summary = await self.memory.get_summary(conversation_id)
        if summary:
            ctx.append(ContextMessage(role="system", content=f"Conversation summary: {summary}"))
        for m in await self.memory.get_window(conversation_id, _CONTEXT_WINDOW):
            ctx.append(ContextMessage(role=m.role.value, content=m.content))
        return ctx

    def _approved_calls(self, esc: Escalation, operator: str) -> list[ToolCall]:
        """Signed copies of the pending calls; refuses incomplete or policy-denied ones."""
        calls = []
        for call in esc.pending_tool_calls:
            try:
                TOOL_ARGS[ToolName(call.name)].model_validate(call.args)
            except (ValueError, ValidationError):
                raise EscalationStateError(
                    f"{call.name} has incomplete arguments; reject it or take the dialog over"
                ) from None
            unsigned = call.model_copy(update={"requires_approval": False, "approved_by": None})
            approved = (
                self.signer.approve(unsigned, operator)
                if self.signer is not None
                else unsigned.model_copy(update={"approved_by": operator})
            )
            if self.policy is not None:
                ctx = {"participant_id": esc.participant_id, "conversation_id": esc.conversation_id}
                decision = self.policy.check(approved, context=ctx)
                if decision.action is not PolicyAction.ALLOW:
                    raise EscalationStateError(f"{call.name} is not allowed: {decision.reason}")
            calls.append(approved)
        return calls

    async def _run_pending(self, esc: Escalation, calls: list[ToolCall]) -> list[ToolResult]:
        if not calls or self.crm is None:
            return []
        # the action runs for the end user who asked, so crm-mcp scopes it to their records
        caller = ToolCaller(participant_id=esc.participant_id)
        results = []
        for call in calls:
            result = await self.crm.call_tool(call, caller=caller)
            log.info(
                "approved_tool_executed",
                escalation_id=esc.id,
                tool=call.name,
                ok=result.ok,
                operator=ApprovalSigner.operator_of(call.approved_by),
            )
            results.append(result)
        return results

    def _compose(self, esc: Escalation, text: str, results: list[ToolResult]) -> str:
        lines = [text.strip()] if text.strip() else []
        lines += [self.renderer(r, esc.language) for r in results]
        return "\n".join(lines)

    async def _deliver(self, esc: Escalation, text: str, operator: str) -> None:
        if isinstance(self.messenger, ChannelMessenger):
            # ChannelMessenger also records who sent the message
            await self.messenger.send(
                conversation_id=esc.conversation_id,
                channel=esc.channel,
                text=text,
                operator=operator,
            )
        else:
            await self.messenger.send(
                conversation_id=esc.conversation_id, channel=esc.channel, text=text
            )
        stored = self.masker.mask(text) if self.masker else text
        await self.memory.append(
            esc.conversation_id,
            Message(role=Role.ASSISTANT, content=stored, name=OPERATOR_NAME),
        )

    # ------------------------------------------------------------------ actions

    async def approve(self, escalation_id: str, operator: str) -> OperatorOutcome:
        """Send the agent draft and run the pending (dangerous) tool calls it proposed."""
        esc = await self._require(escalation_id)
        if not esc.suggested_answer and not esc.pending_tool_calls:
            raise EscalationStateError("nothing to approve: no draft and no pending tool calls")
        return await self._answer(esc, operator, esc.suggested_answer or "", edited=False)

    async def edit(self, escalation_id: str, operator: str, text: str) -> OperatorOutcome:
        """Send the operator's corrected answer; pending tool calls are dropped, never run."""
        if not text.strip():
            raise EscalationStateError("edited answer is empty")
        esc = await self._require(escalation_id)
        return await self._answer(esc, operator, text, edited=True)

    async def reject(self, escalation_id: str, operator: str, text: str = "") -> OperatorOutcome:
        """Decline the request: nothing runs; the user gets ``text`` or a standard notice."""
        esc = await self._require(escalation_id)
        message = text.strip() or REQUEST_DECLINED[esc.language]
        updated = await self.store.reject(esc.id, operator, message)
        self._log_dropped(esc, operator, "rejected")
        await self._deliver(esc, message, operator)
        return OperatorOutcome(updated, sent_text=message)

    def _log_dropped(self, esc: Escalation, operator: str, how: str) -> None:
        if esc.pending_tool_calls:
            log.info(
                "pending_tool_calls_dropped",
                escalation_id=esc.id,
                tools=[c.name for c in esc.pending_tool_calls],
                operator=operator,
                how=how,
            )

    async def _answer(
        self, esc: Escalation, operator: str, text: str, *, edited: bool
    ) -> OperatorOutcome:
        if esc.status not in (EscalationStatus.PENDING, EscalationStatus.TAKEN_OVER):
            raise EscalationStateError(f"escalation {esc.id} is already {esc.status.value}")
        calls: list[ToolCall] = []
        if not edited and esc.pending_tool_calls:
            if self.crm is None:
                raise EscalationStateError("no CRM client configured to run approved tool calls")
            calls = self._approved_calls(esc, operator)
        context = await self.context(esc.conversation_id)
        # transition first: a double click fails here instead of running tools twice
        if edited:
            example = await self.store.edit(esc.id, operator, text, context=context)
            self._log_dropped(esc, operator, "edited")
        else:
            answer = text or ", ".join(c.name for c in esc.pending_tool_calls)
            example = await self.store.approve(esc.id, operator, context=context, answer=answer)
        results = await self._run_pending(esc, calls)
        sent = self._compose(esc, text, results)
        await self._deliver(esc, sent, operator)
        updated = await self._require(esc.id)
        return OperatorOutcome(updated, sent_text=sent, tool_results=results, example=example)

    async def take_over(self, escalation_id: str, operator: str) -> OperatorOutcome:
        esc = await self.store.take_over(escalation_id, operator)
        notice = OPERATOR_JOINED[esc.language]
        await self._deliver(esc, notice, operator)
        return OperatorOutcome(esc, sent_text=notice)

    async def reply(self, escalation_id: str, operator: str, text: str) -> OperatorOutcome:
        """Free-form message while the dialog is taken over."""
        esc = await self._require(escalation_id)
        if esc.status is not EscalationStatus.TAKEN_OVER:
            raise EscalationStateError("take the conversation over before replying")
        if not text.strip():
            raise EscalationStateError("reply is empty")
        await self._deliver(esc, text, operator)
        return OperatorOutcome(esc, sent_text=text)

    async def close(self, escalation_id: str, operator: str) -> OperatorOutcome:
        before = await self._require(escalation_id)
        esc = await self.store.close(escalation_id)
        sent = None
        if before.status is EscalationStatus.TAKEN_OVER:
            sent = OPERATOR_LEFT[esc.language]
            await self._deliver(esc, sent, operator)
        return OperatorOutcome(esc, sent_text=sent)
