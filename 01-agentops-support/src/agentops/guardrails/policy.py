"""Action policy: which tool calls the agent may run on its own.

Order of checks (``PolicyDecision.reason`` values are part of the contract):
unknown tool -> DENY ``unknown_tool``; args invalid -> DENY ``invalid_args``; anonymous
user touching participant records -> DENY ``login_required``; acting for another
participant -> DENY ``identity_mismatch``; dangerous tool without a valid operator approval
-> REQUIRE_APPROVAL ``dangerous_tool`` / ``invalid_approval``; else ALLOW ``ok``.

The policy is pure (no I/O): ownership of a record id (APP-/PAY-) is enforced by the
crm-mcp server, which scopes every end-user call to the caller's participant.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from pydantic import ValidationError

from agentops.core.approval import ApprovalSigner
from agentops.core.config import Settings, get_settings
from agentops.core.logging import get_logger
from agentops.core.tools import RECORD_TOOLS, TOOL_ARGS, ToolName
from agentops.core.types import PolicyAction, PolicyDecision, ToolCall

__all__ = [
    "REASON_DANGEROUS",
    "REASON_IDENTITY",
    "REASON_INVALID_APPROVAL",
    "REASON_INVALID_ARGS",
    "REASON_LOGIN",
    "REASON_OK",
    "REASON_UNKNOWN",
    "ApprovalSigner",
    "DefaultActionPolicy",
]

log = get_logger(__name__)

REASON_UNKNOWN = "unknown_tool"
REASON_INVALID_ARGS = "invalid_args"
REASON_LOGIN = "login_required"
REASON_IDENTITY = "identity_mismatch"
REASON_DANGEROUS = "dangerous_tool"
REASON_INVALID_APPROVAL = "invalid_approval"
REASON_OK = "ok"

_TOOL_NAMES: frozenset[str] = frozenset(t.value for t in ToolName)
_RECORD_TOOLS: frozenset[str] = frozenset(t.value for t in RECORD_TOOLS)


class DefaultActionPolicy:
    """Implements ``core.protocols.ActionPolicy``. Pure, synchronous, no I/O."""

    def __init__(
        self,
        dangerous_tools: Iterable[str] | None = None,
        *,
        settings: Settings | None = None,
        signer: ApprovalSigner | None = None,
    ) -> None:
        if dangerous_tools is None:
            dangerous_tools = (settings or get_settings()).dangerous_tools
        self.dangerous_tools: frozenset[str] = frozenset(str(t) for t in dangerous_tools)
        # None: any non-empty approved_by counts (unit tests); the app always wires a signer
        self.signer = signer

    def is_dangerous(self, name: str) -> bool:
        return name in self.dangerous_tools

    def _decide(self, call: ToolCall, context: dict[str, Any] | None) -> PolicyDecision:
        if call.name not in _TOOL_NAMES:
            return PolicyDecision(action=PolicyAction.DENY, reason=REASON_UNKNOWN)
        try:
            TOOL_ARGS[ToolName(call.name)].model_validate(call.args)
        except ValidationError:
            return PolicyDecision(action=PolicyAction.DENY, reason=REASON_INVALID_ARGS)

        ctx = context or {}
        ctx_pid = ctx.get("participant_id")
        arg_pid = call.args.get("participant_id")
        # a context that names no participant is an anonymous end user (not a back office call)
        anonymous = "participant_id" in ctx and not ctx_pid
        if anonymous and call.name in _RECORD_TOOLS:
            return PolicyDecision(action=PolicyAction.DENY, reason=REASON_LOGIN)
        if arg_pid and (anonymous or (ctx_pid and str(ctx_pid) != str(arg_pid))):
            return PolicyDecision(action=PolicyAction.DENY, reason=REASON_IDENTITY)

        if self.is_dangerous(call.name):
            if not call.approved_by:
                return PolicyDecision(action=PolicyAction.REQUIRE_APPROVAL, reason=REASON_DANGEROUS)
            if self.signer is not None and not self.signer.verify(call):
                return PolicyDecision(
                    action=PolicyAction.REQUIRE_APPROVAL, reason=REASON_INVALID_APPROVAL
                )
        return PolicyDecision(action=PolicyAction.ALLOW, reason=REASON_OK)

    def check(self, call: ToolCall, *, context: dict[str, Any] | None = None) -> PolicyDecision:
        decision = self._decide(call, context)
        if not decision.allowed:
            log.info(
                "policy_decision",
                tool=call.name,
                action=decision.action.value,
                reason=decision.reason,
                conversation_id=(context or {}).get("conversation_id"),
            )
        return decision

    def apply(
        self, call: ToolCall, *, context: dict[str, Any] | None = None
    ) -> tuple[ToolCall, PolicyDecision]:
        """``check`` plus a copy of the call with ``requires_approval`` set accordingly."""
        decision = self.check(call, context=context)
        flagged = call.model_copy(
            update={"requires_approval": decision.action is PolicyAction.REQUIRE_APPROVAL}
        )
        return flagged, decision
