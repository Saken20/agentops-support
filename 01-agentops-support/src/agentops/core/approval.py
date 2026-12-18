"""HMAC approval tokens for dangerous tool calls.

The operator panel issues a token bound to the tool name, its canonical args and the
operator; the agent-side ActionPolicy and the crm-mcp server both verify it, so an approval
for one payment cannot be replayed for another and no MCP client can skip the panel.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from functools import lru_cache
from typing import Any

from agentops.core.tools import canonical_args
from agentops.core.types import ToolCall

__all__ = ["ApprovalSigner", "process_secret"]


def _canonical_json(args: dict[str, Any]) -> str:
    return json.dumps(args, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


@lru_cache(maxsize=8)
def process_secret(purpose: str) -> str:
    """Random per-process secret for dev runs without a configured one (not shared)."""
    return secrets.token_hex(32)


class ApprovalSigner:
    """Tokens of the form ``"<operator>:<hex sig>"`` over name + canonical args + operator."""

    def __init__(self, secret: str | bytes) -> None:
        if not secret:
            raise ValueError("ApprovalSigner needs a non-empty secret")
        self._key = secret.encode() if isinstance(secret, str) else secret

    def _sig(self, name: str, args: dict[str, Any], operator: str) -> str:
        msg = f"{name}\n{_canonical_json(canonical_args(name, args))}\n{operator}".encode()
        return hmac.new(self._key, msg, hashlib.sha256).hexdigest()

    def issue(self, call: ToolCall, operator: str) -> str:
        if not operator or ":" in operator:
            raise ValueError("operator must be non-empty and must not contain ':'")
        return f"{operator}:{self._sig(call.name, call.args, operator)}"

    def approve(self, call: ToolCall, operator: str) -> ToolCall:
        """Copy of ``call`` carrying a token in ``approved_by``."""
        return call.model_copy(update={"approved_by": self.issue(call, operator)})

    def verify(self, call: ToolCall) -> bool:
        return self.verify_token(call.name, call.args, call.approved_by)

    def verify_token(self, name: str, args: dict[str, Any], token: str | None) -> bool:
        operator, sep, sig = (token or "").partition(":")
        if not sep or not operator or not sig:
            return False
        return hmac.compare_digest(sig, self._sig(name, args, operator))

    @staticmethod
    def operator_of(token: str | None) -> str | None:
        if not token:
            return None
        return token.partition(":")[0] or None
