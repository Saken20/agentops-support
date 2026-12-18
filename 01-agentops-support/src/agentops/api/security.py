"""Operator authentication, CSRF protection and signed web chat sessions.

* Operators log in with HTTP Basic against ``OPERATOR_ACCOUNTS`` ("alice:pw,bob:pw"); the
  authenticated name is the operator identity (never a form field or cookie).
* Every state-changing operator request must be same-origin; panel forms also carry an
  HMAC CSRF token bound to the operator.
* Web chat identity lives in a server-issued token: ``conversation_id`` and
  ``participant_id`` are bound to it, so a client can neither pick another dialog nor
  switch identity mid-conversation.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import re
import secrets
from dataclasses import dataclass

from fastapi import HTTPException, Request

from agentops.core.config import Settings
from agentops.core.logging import get_logger
from agentops.core.types import new_id

log = get_logger(__name__)

OPERATOR_REALM = "agentops-operator"
DEV_OPERATOR = "operator"
CSRF_FIELD = "csrf"
CHAT_TOKEN_HEADER = "X-Conversation-Token"
_OPERATOR_NAME = re.compile(r"^[A-Za-z0-9_.\-]{1,64}$")
_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


def parse_accounts(raw: str) -> dict[str, str]:
    """``"alice:pw1, bob:pw2"`` -> ``{"alice": "pw1", "bob": "pw2"}``."""
    accounts: dict[str, str] = {}
    for item in raw.split(","):
        name, sep, password = item.strip().partition(":")
        if not item.strip():
            continue
        if not sep or not password or not _OPERATOR_NAME.fullmatch(name):
            raise ValueError("OPERATOR_ACCOUNTS must look like 'name:password,name2:password2'")
        if password == "__GENERATE__":
            raise ValueError(
                "OPERATOR_ACCOUNTS has a placeholder password: run scripts/init_env.py"
            )
        accounts[name] = password
    return accounts


@dataclass(frozen=True)
class ChatSession:
    conversation_id: str
    participant_id: str | None


class Security:
    """Credentials and HMAC keys for one app instance."""

    def __init__(self, settings: Settings) -> None:
        raw = settings.operator_accounts
        accounts = parse_accounts(raw.get_secret_value()) if raw is not None else {}
        if not accounts:
            if settings.app_env == "prod":
                raise RuntimeError("OPERATOR_ACCOUNTS must be set in prod")
            # dev only: random per-process password, shown once so the panel is usable
            accounts = {DEV_OPERATOR: secrets.token_urlsafe(12)}
            log.warning(
                "operator_dev_login",
                operator=DEV_OPERATOR,
                password=accounts[DEV_OPERATOR],
                hint="set OPERATOR_ACCOUNTS to configure real operator logins",
            )
        self._accounts = accounts
        self._key = settings.secret("session_secret").encode()
        self.demo_login = settings.web_demo_login

    # ------------------------------------------------------------------ operators

    def authenticate(self, request: Request) -> str | None:
        scheme, _, encoded = request.headers.get("authorization", "").partition(" ")
        if scheme.lower() != "basic" or not encoded:
            return None
        try:
            decoded = base64.b64decode(encoded, validate=True).decode()
        except (binascii.Error, UnicodeDecodeError):
            return None
        name, _, password = decoded.partition(":")
        expected = self._accounts.get(name)
        # compare against a dummy for unknown names so timing does not reveal accounts
        ok = hmac.compare_digest(password.encode(), (expected or "\0").encode())
        return name if ok and expected is not None else None

    def _sign(self, purpose: str, value: str) -> str:
        return hmac.new(self._key, f"{purpose}\n{value}".encode(), hashlib.sha256).hexdigest()

    def csrf_token(self, operator: str) -> str:
        return self._sign("csrf", operator)

    def check_csrf(self, operator: str, token: str | None) -> None:
        if not token or not hmac.compare_digest(token, self.csrf_token(operator)):
            raise HTTPException(403, "invalid CSRF token")

    # ------------------------------------------------------------------ web chat

    def new_chat(self, participant_id: str | None) -> tuple[ChatSession, str]:
        session = ChatSession(new_id("web:"), participant_id)
        return session, self.chat_token(session)

    def chat_token(self, session: ChatSession) -> str:
        payload = f"{session.conversation_id}|{session.participant_id or ''}"
        body = base64.urlsafe_b64encode(payload.encode()).decode().rstrip("=")
        return f"{body}.{self._sign('chat', payload)}"

    def verify_chat(self, token: str | None) -> ChatSession | None:
        body, sep, sig = (token or "").partition(".")
        if not sep:
            return None
        try:
            payload = base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)).decode()
        except (binascii.Error, UnicodeDecodeError, ValueError):
            return None
        if not hmac.compare_digest(sig, self._sign("chat", payload)):
            return None
        cid, _, pid = payload.partition("|")
        return ChatSession(cid, pid or None)


def same_origin(request: Request) -> bool:
    """Browser requests must come from our own origin (Fetch Metadata, then Origin)."""
    site = request.headers.get("sec-fetch-site")
    if site is not None and site not in {"same-origin", "none"}:
        return False
    origin = request.headers.get("origin")
    if origin is None:
        return True  # non-browser client (browsers send Origin on every cross-site POST)
    own = f"{request.url.scheme}://{request.url.netloc}"
    forwarded = request.headers.get("x-forwarded-host")
    allowed = {own} | ({f"{request.url.scheme}://{forwarded}"} if forwarded else set())
    return origin in allowed


def operator_from_request(request: Request, security: Security) -> str:
    """Authenticated operator name; 401 without credentials, 403 for cross-site writes."""
    operator = security.authenticate(request)
    if operator is None:
        challenge = {"WWW-Authenticate": f'Basic realm="{OPERATOR_REALM}"'}
        raise HTTPException(401, "operator login required", headers=challenge)
    if request.method not in _SAFE_METHODS and not same_origin(request):
        log.warning("operator_cross_site_blocked", operator=operator, path=request.url.path)
        raise HTTPException(403, "cross-site request blocked")
    return operator


__all__ = [
    "CHAT_TOKEN_HEADER",
    "CSRF_FIELD",
    "ChatSession",
    "Security",
    "operator_from_request",
    "parse_accounts",
    "same_origin",
]
