"""``crm-mcp``: FastMCP server exposing the mock CRM as MCP tools.

Every tool's advertised ``inputSchema`` is the JSON schema of its ``core.tools.TOOL_ARGS``
model, and every call is re-validated with that model, so the "exactly one lookup key"
rules hold for any MCP client, not just ours. Business errors surface as
``isError=True`` with text ``"<ToolErrorCode>: <detail>"``.

Trust model: the streamable-HTTP endpoint requires a bearer token (only the api holds it).
A call whose ``_meta`` names a caller (``agentops/caller``) acts for that end user and is
scoped to their own records; dangerous tools additionally need an HMAC operator approval
(``agentops/approval``) issued by the panel, so no MCP client can bypass human approval.
"""

from __future__ import annotations

import hmac
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, TypeVar

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.tools import Tool
from mcp.server.lowlevel.server import request_ctx
from mcp.types import ToolAnnotations
from pydantic import BaseModel, ValidationError
from sqlalchemy.ext.asyncio import AsyncEngine
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from agentops.core.approval import ApprovalSigner
from agentops.core.config import DATA_DIR, Settings, get_settings
from agentops.core.datasets import load_crm_seed
from agentops.core.domain import PARTICIPANT_ID_RE, ParticipantPublic
from agentops.core.errors import ToolError
from agentops.core.logging import get_logger
from agentops.core.tools import (
    META_APPROVAL,
    META_CALLER,
    RECORD_TOOLS,
    TOOL_ARGS,
    BookSlotArgs,
    CheckPaymentStatusArgs,
    CreatePaymentArgs,
    CreateTicketArgs,
    DeleteApplicationArgs,
    GetApplicationStatusArgs,
    ListFreeSlotsArgs,
    SearchParticipantArgs,
    ToolErrorCode,
    ToolName,
    is_dangerous,
)
from agentops.crm.db import create_engine, create_session_factory, init_db
from agentops.crm.repository import CRMRepository, tool_error
from agentops.crm.seed import load_seed

log = get_logger(__name__)

SERVER_NAME = "crm-mcp"
DANGEROUS_PREFIX = "[DANGEROUS - requires operator approval]"
DEFAULT_SEED_PATH = DATA_DIR / "crm_seed.json"

A = TypeVar("A", bound=BaseModel)
JSONDict = dict[str, Any]

# id formats only, never sample ids: small models copy a concrete example id into their args
_DESCRIPTIONS: dict[ToolName, str] = {
    ToolName.GET_APPLICATION_STATUS: (
        "Status of a participant's application. Pass exactly one of application_id "
        "(APP-XXXXXX) or participant_id (PRT-XXXXX, returns their latest application)."
    ),
    ToolName.CHECK_PAYMENT_STATUS: (
        "Payments and their statuses. Pass exactly one of payment_id (PAY-XXXXXX), "
        "application_id, or participant_id (payments of their latest application)."
    ),
    ToolName.CREATE_TICKET: (
        "Open a support ticket (request / question / complaint) on behalf of the user. "
        "Returns the ticket with its id TCK-XXXXXX."
    ),
    ToolName.BOOK_SLOT: (
        "Book a consultation slot for participant_id: either a concrete slot_id (SLOT-XXXX) "
        "or a date (YYYY-MM-DD) with optional time (HH:MM) to take the first free slot."
    ),
    ToolName.LIST_FREE_SLOTS: (
        "List free consultation slots, optionally between date_from and date_to (YYYY-MM-DD)."
    ),
    ToolName.SEARCH_PARTICIPANT: (
        "Find participants by name, company, email, phone, BIN or IIN; 'tg:<id>' matches a "
        "Telegram user id. Returns only id, name, company and language (no personal data)."
    ),
    ToolName.CREATE_PAYMENT: (
        f"{DANGEROUS_PREFIX} Create a pending payment of amount_kzt for an application."
    ),
    ToolName.DELETE_APPLICATION: (
        f"{DANGEROUS_PREFIX} Withdraw (soft-delete) an application, with an optional reason."
    ),
}

_READ_ONLY: frozenset[ToolName] = frozenset(
    {
        ToolName.GET_APPLICATION_STATUS,
        ToolName.CHECK_PAYMENT_STATUS,
        ToolName.LIST_FREE_SLOTS,
        ToolName.SEARCH_PARTICIPANT,
    }
)


def _validate(model: type[A], raw: JSONDict) -> A:
    try:
        return model.model_validate(raw)
    except ValidationError as exc:
        # field locations + messages only: pydantic's default text echoes the input (PII)
        problems = "; ".join(
            f"{'.'.join(str(p) for p in err['loc']) or 'args'}: {err['msg']}"
            for err in exc.errors()
        )
        raise tool_error(ToolErrorCode.INVALID_ARGS, problems) from None


async def _guarded(name: ToolName, call: Callable[[], Awaitable[JSONDict]]) -> JSONDict:
    """Run a tool body: business ToolErrors pass through, anything else becomes ``internal``."""
    started = perf_counter()
    try:
        result = await call()
    except ToolError as exc:
        log.info("mcp_tool_error", tool=name.value, error=str(exc))
        raise
    except Exception as exc:
        log.exception("mcp_tool_crashed", tool=name.value)
        raise tool_error(ToolErrorCode.INTERNAL, type(exc).__name__) from exc
    log.info(
        "mcp_tool_ok",
        tool=name.value,
        latency_ms=round((perf_counter() - started) * 1000, 2),
    )
    return result


@dataclass(frozen=True)
class Caller:
    """Who a call acts for: ``scoped`` end user (own records only) or the back office."""

    scoped: bool
    participant_id: str | None = None

    def owns(self, participant_id: str | None) -> bool:
        return not self.scoped or (
            self.participant_id is not None and participant_id == self.participant_id
        )


BACK_OFFICE = Caller(scoped=False)
_PRT_RE = re.compile(PARTICIPANT_ID_RE)
_RECORD_NAMES = frozenset(t.value for t in RECORD_TOOLS)
MIN_DIRECTORY_QUERY = 3


def _request_meta() -> JSONDict:
    try:
        meta = request_ctx.get().meta
    except LookupError:  # called outside an MCP request (direct unit calls)
        return {}
    return meta.model_dump(exclude_none=True) if meta is not None else {}


def _caller() -> Caller:
    raw = _request_meta().get(META_CALLER)
    if raw is None:
        return BACK_OFFICE
    pid = raw.get("participant_id") if isinstance(raw, dict) else "invalid"
    if pid is not None and not (isinstance(pid, str) and _PRT_RE.fullmatch(pid)):
        raise tool_error(ToolErrorCode.DENIED, "malformed caller")
    return Caller(scoped=True, participant_id=pid)


def _check_identity(caller: Caller, tool: ToolName, participant_arg: str | None) -> None:
    """End users: records need a login, and participant_id may only be their own."""
    if not caller.scoped:
        return
    if caller.participant_id is None and (tool.value in _RECORD_NAMES or participant_arg):
        raise tool_error(ToolErrorCode.DENIED, "login required")
    if participant_arg is not None and participant_arg != caller.participant_id:
        raise tool_error(ToolErrorCode.DENIED, "participant mismatch")


def _build_tools(repo: CRMRepository, approvals: ApprovalSigner | None) -> list[Tool]:
    # Explicit signatures give FastMCP a loose arg model; the strict one is TOOL_ARGS.

    def require_approval(name: ToolName, args: BaseModel) -> None:
        token = _request_meta().get(META_APPROVAL)
        payload = args.model_dump(mode="json", exclude_none=True)
        if (
            approvals is None
            or not isinstance(token, str)
            or not approvals.verify_token(name.value, payload, token)
        ):
            raise tool_error(
                ToolErrorCode.APPROVAL_REQUIRED, f"{name.value} needs a valid operator approval"
            )
        log.info("mcp_approved_call", tool=name.value, operator=ApprovalSigner.operator_of(token))

    async def owned_application(caller: Caller, application_id: str) -> Any:
        app = await repo.get_application(application_id)
        # someone else's record looks exactly like a missing one (no existence oracle)
        if app is None or not caller.owns(app.participant_id):
            raise tool_error(ToolErrorCode.NOT_FOUND, f"application {application_id}")
        return app

    async def get_application_status(
        application_id: str | None = None, participant_id: str | None = None
    ) -> JSONDict:
        async def body() -> JSONDict:
            caller = _caller()
            args = _validate(
                GetApplicationStatusArgs,
                _set_args(application_id=application_id, participant_id=participant_id),
            )
            _check_identity(caller, ToolName.GET_APPLICATION_STATUS, args.participant_id)
            if args.application_id is not None:
                app = await owned_application(caller, args.application_id)
            else:
                assert args.participant_id is not None
                app = await repo.latest_application(args.participant_id)
                if app is None:
                    raise tool_error(
                        ToolErrorCode.NOT_FOUND, f"application of participant {args.participant_id}"
                    )
            return dict(app.model_dump(mode="json"))

        return await _guarded(ToolName.GET_APPLICATION_STATUS, body)

    async def check_payment_status(
        payment_id: str | None = None,
        application_id: str | None = None,
        participant_id: str | None = None,
    ) -> JSONDict:
        async def body() -> JSONDict:
            caller = _caller()
            args = _validate(
                CheckPaymentStatusArgs,
                _set_args(
                    payment_id=payment_id,
                    application_id=application_id,
                    participant_id=participant_id,
                ),
            )
            _check_identity(caller, ToolName.CHECK_PAYMENT_STATUS, args.participant_id)
            if args.application_id is not None:
                await owned_application(caller, args.application_id)
            payments = await repo.get_payments(
                payment_id=args.payment_id,
                application_id=args.application_id,
                participant_id=args.participant_id,
            )
            if caller.scoped:
                owners = {
                    app_id: (await repo.get_application(app_id))
                    for app_id in {p.application_id for p in payments}
                }
                payments = [
                    p
                    for p in payments
                    if (app := owners[p.application_id]) is not None
                    and caller.owns(app.participant_id)
                ]
            return {"items": [p.model_dump(mode="json") for p in payments]}

        return await _guarded(ToolName.CHECK_PAYMENT_STATUS, body)

    async def create_ticket(
        subject: str,
        description: str,
        category: str | None = None,
        priority: str | None = None,
        participant_id: str | None = None,
        conversation_id: str | None = None,
    ) -> JSONDict:
        async def body() -> JSONDict:
            caller = _caller()
            args = _validate(
                CreateTicketArgs,
                _set_args(
                    subject=subject,
                    description=description,
                    category=category,
                    priority=priority,
                    participant_id=participant_id,
                    conversation_id=conversation_id,
                ),
            )
            _check_identity(caller, ToolName.CREATE_TICKET, args.participant_id)
            return (await repo.create_ticket(args)).model_dump(mode="json")

        return await _guarded(ToolName.CREATE_TICKET, body)

    async def book_slot(
        participant_id: str,
        slot_id: str | None = None,
        date: str | None = None,
        time: str | None = None,
        topic: str | None = None,
    ) -> JSONDict:
        async def body() -> JSONDict:
            caller = _caller()
            args = _validate(
                BookSlotArgs,
                _set_args(
                    participant_id=participant_id,
                    slot_id=slot_id,
                    date=date,
                    time=time,
                    topic=topic,
                ),
            )
            _check_identity(caller, ToolName.BOOK_SLOT, args.participant_id)
            return (await repo.book_slot(args)).model_dump(mode="json")

        return await _guarded(ToolName.BOOK_SLOT, body)

    async def list_free_slots(
        date_from: str | None = None, date_to: str | None = None, limit: int | None = None
    ) -> JSONDict:
        async def body() -> JSONDict:
            args = _validate(
                ListFreeSlotsArgs, _set_args(date_from=date_from, date_to=date_to, limit=limit)
            )
            slots = await repo.list_free_slots(args.date_from, args.date_to, args.limit)
            return {"items": [s.model_dump(mode="json") for s in slots]}

        return await _guarded(ToolName.LIST_FREE_SLOTS, body)

    async def search_participant(query: str, limit: int | None = None) -> JSONDict:
        async def body() -> JSONDict:
            caller = _caller()
            args = _validate(SearchParticipantArgs, _set_args(query=query, limit=limit))
            if caller.scoped:
                # end users get the public company directory only: no names, ids or identifiers
                if len(args.query.strip()) < MIN_DIRECTORY_QUERY:
                    return {"items": []}
                companies = await repo.search_companies(args.query, args.limit)
                return {"items": [{"company": c} for c in companies]}
            found = await repo.search_participants(args.query, args.limit)
            # PII-free projection: IIN / BIN / phone / email never leave the server
            public = [ParticipantPublic.model_validate(p, from_attributes=True) for p in found]
            return {"items": [p.model_dump(mode="json") for p in public]}

        return await _guarded(ToolName.SEARCH_PARTICIPANT, body)

    async def create_payment(application_id: str, amount_kzt: int) -> JSONDict:
        async def body() -> JSONDict:
            caller = _caller()
            args = _validate(
                CreatePaymentArgs, _set_args(application_id=application_id, amount_kzt=amount_kzt)
            )
            require_approval(ToolName.CREATE_PAYMENT, args)
            _check_identity(caller, ToolName.CREATE_PAYMENT, None)
            await owned_application(caller, args.application_id)
            return (await repo.create_payment(args)).model_dump(mode="json")

        return await _guarded(ToolName.CREATE_PAYMENT, body)

    async def delete_application(application_id: str, reason: str | None = None) -> JSONDict:
        async def body() -> JSONDict:
            caller = _caller()
            args = _validate(
                DeleteApplicationArgs, _set_args(application_id=application_id, reason=reason)
            )
            require_approval(ToolName.DELETE_APPLICATION, args)
            _check_identity(caller, ToolName.DELETE_APPLICATION, None)
            await owned_application(caller, args.application_id)
            return (await repo.delete_application(args)).model_dump(mode="json")

        return await _guarded(ToolName.DELETE_APPLICATION, body)

    fns: dict[ToolName, Callable[..., Awaitable[JSONDict]]] = {
        ToolName.GET_APPLICATION_STATUS: get_application_status,
        ToolName.CHECK_PAYMENT_STATUS: check_payment_status,
        ToolName.CREATE_TICKET: create_ticket,
        ToolName.BOOK_SLOT: book_slot,
        ToolName.LIST_FREE_SLOTS: list_free_slots,
        ToolName.SEARCH_PARTICIPANT: search_participant,
        ToolName.CREATE_PAYMENT: create_payment,
        ToolName.DELETE_APPLICATION: delete_application,
    }
    return [_make_tool(name, fn) for name, fn in fns.items()]


def _set_args(**values: Any) -> JSONDict:
    """Drop unset params so the args model applies its own defaults."""
    return {k: v for k, v in values.items() if v is not None}


def _make_tool(name: ToolName, fn: Callable[..., Awaitable[JSONDict]]) -> Tool:
    dangerous = is_dangerous(name.value)
    tool = Tool.from_function(
        fn,
        name=name.value,
        description=_DESCRIPTIONS[name],
        annotations=ToolAnnotations(
            title=name.value.replace("_", " "),
            readOnlyHint=name in _READ_ONLY,
            destructiveHint=dangerous,
            idempotentHint=name in _READ_ONLY,
            openWorldHint=False,
        ),
        meta={"dangerous": dangerous},
        structured_output=True,
    )
    # advertise the strict schema (patterns, enums, bounds) so LLMs fill args correctly
    return tool.model_copy(update={"parameters": TOOL_ARGS[name].model_json_schema()})


def build_server(
    repo: CRMRepository,
    *,
    approvals: ApprovalSigner | None = None,
    host: str = "127.0.0.1",
    port: int = 8001,
) -> FastMCP:
    """FastMCP ``crm-mcp`` with one tool per ``ToolName`` (+ ``GET /health``).

    ``approvals`` verifies operator approval tokens; without it dangerous tools always fail.
    """
    server = FastMCP(
        SERVER_NAME,
        instructions=(
            "Mock CRM of a tech park: participants, applications, payments, consultation "
            "slots and support tickets. Tools marked DANGEROUS need operator approval."
        ),
        tools=_build_tools(repo, approvals),
        host=host,
        port=port,
        streamable_http_path="/mcp",
    )

    async def health(_request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok", "server": SERVER_NAME})

    # plain call instead of decorator syntax: the SDK decorator is untyped
    server.custom_route("/health", methods=["GET"])(health)
    return server


@asynccontextmanager
async def crm_server_from_settings(
    settings: Settings | None = None, *, seed_path: Path | None = None
) -> AsyncIterator[FastMCP]:
    """Server on ``DATABASE_URL`` (tables created, seeded if empty); disposes the engine on exit."""
    server, engine = await _build_from_settings(settings, seed_path)
    try:
        yield server
    finally:
        await engine.dispose()


async def build_server_from_settings(
    settings: Settings | None = None, *, seed_path: Path | None = None
) -> FastMCP:
    """Like :func:`crm_server_from_settings`, for callers that own the process lifetime."""
    server, _engine = await _build_from_settings(settings, seed_path)
    return server


async def _build_from_settings(
    settings: Settings | None, seed_path: Path | None
) -> tuple[FastMCP, AsyncEngine]:
    settings = settings or get_settings()
    engine = create_engine(settings.database_url)
    try:
        await init_db(engine)
        session_factory = create_session_factory(engine)
        path = seed_path or DEFAULT_SEED_PATH
        if path.exists():
            await load_seed(session_factory, load_crm_seed(path), if_empty=True)
        else:
            log.warning("crm_seed_missing", path=str(path))
    except BaseException:
        await engine.dispose()
        raise
    repo = CRMRepository(session_factory)
    approvals = ApprovalSigner(settings.secret("approval_secret"))
    server = build_server(repo, approvals=approvals, host=settings.mcp_host, port=settings.mcp_port)
    return server, engine


class BearerAuthMiddleware:
    """Pure ASGI guard: every HTTP path except the open ones needs ``Bearer <token>``."""

    def __init__(self, app: ASGIApp, token: str, open_paths: frozenset[str]) -> None:
        self.app = app
        self._expected = f"Bearer {token}".encode()
        self.open_paths = open_paths

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["path"] not in self.open_paths:
            got = dict(scope.get("headers") or []).get(b"authorization", b"")
            if not hmac.compare_digest(got, self._expected):
                response = JSONResponse({"error": "unauthorized"}, status_code=401)
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


def build_http_app(server: FastMCP, settings: Settings) -> ASGIApp:
    """Streamable-HTTP ASGI app; refuses a non-loopback bind without ``MCP_AUTH_TOKEN``."""
    app: ASGIApp = server.streamable_http_app()
    token = settings.mcp_auth_token
    if token is None:
        if not settings.mcp_host_is_loopback:
            raise RuntimeError(
                f"crm-mcp would listen on {settings.mcp_host} without auth: set MCP_AUTH_TOKEN"
            )
        log.warning("crm_mcp_no_auth", host=settings.mcp_host)
        return app
    return BearerAuthMiddleware(app, token.get_secret_value(), frozenset({"/health"}))


__all__ = [
    "DANGEROUS_PREFIX",
    "SERVER_NAME",
    "BearerAuthMiddleware",
    "Caller",
    "build_http_app",
    "build_server",
    "build_server_from_settings",
    "crm_server_from_settings",
]
