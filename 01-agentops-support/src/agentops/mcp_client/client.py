"""``CRMToolClient`` over an MCP ``ClientSession`` (streamable HTTP in prod, in-memory in tests).

The agent reaches the CRM only through this facade. ``call_tool`` never raises for tool
problems: every failure becomes ``ToolResult(ok=False, error_code=<ToolErrorCode>)``.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from datetime import timedelta
from time import perf_counter
from typing import TYPE_CHECKING, Any

from mcp import ClientSession
from mcp.shared.exceptions import McpError
from mcp.types import CallToolResult, TextContent
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode
from pydantic import ValidationError

from agentops.core.config import Settings, get_settings
from agentops.core.logging import get_logger, get_pii_masker
from agentops.core.protocols import CRMToolClient
from agentops.core.telemetry import (
    ATTR_LATENCY_MS,
    ATTR_TOOL_ARGS,
    ATTR_TOOL_ERROR,
    ATTR_TOOL_NAME,
    ATTR_TOOL_OK,
    ATTR_TOOL_REQUIRES_APPROVAL,
    SPAN_TOOL_PREFIX,
    masked_json,
)
from agentops.core.tools import (
    META_APPROVAL,
    META_CALLER,
    TOOL_ARGS,
    ToolErrorCode,
    ToolName,
    is_dangerous,
    split_tool_error,
)
from agentops.core.types import ToolCall, ToolCaller, ToolResult, ToolSpec

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

log = get_logger(__name__)
_tracer = trace.get_tracer("agentops.mcp_client")

# FastMCP wraps tool exceptions as "Error executing tool <name>: <our message>"
_FASTMCP_PREFIX = re.compile(r"^Error executing tool [\w\-]+:\s*")
_INPUT_VALIDATION_PREFIX = "Input validation error:"
DEFAULT_TIMEOUT_S = 30.0


def _mask(text: str) -> str:
    masker = get_pii_masker()
    return masker.mask(text) if masker is not None else text


def _validation_summary(exc: ValidationError) -> str:
    # locations + messages only; pydantic's str(exc) echoes raw input values (PII)
    return "; ".join(
        f"{'.'.join(str(p) for p in err['loc']) or 'args'}: {err['msg']}" for err in exc.errors()
    )


class MCPCRMClient:
    """Implements ``core.protocols.CRMToolClient`` on top of an initialised ``ClientSession``."""

    def __init__(self, session: ClientSession) -> None:
        self._session = session
        self._tools: list[ToolSpec] | None = None

    @property
    def session(self) -> ClientSession:
        return self._session

    async def list_tools(self) -> list[ToolSpec]:
        """Tool specs with JSON schemas for the LLM (cached: the server's catalogue is static)."""
        if self._tools is None:
            result = await self._session.list_tools()
            specs: list[ToolSpec] = []
            for tool in result.tools:
                destructive = bool(tool.annotations and tool.annotations.destructiveHint)
                specs.append(
                    ToolSpec(
                        name=tool.name,
                        description=tool.description or "",
                        input_schema=dict(tool.inputSchema),
                        # local catalogue is authoritative; server hint can only add danger
                        dangerous=is_dangerous(tool.name) or destructive,
                    )
                )
            self._tools = specs
        return list(self._tools)

    async def call_tool(self, call: ToolCall, *, caller: ToolCaller | None = None) -> ToolResult:
        started = perf_counter()
        with _tracer.start_as_current_span(f"{SPAN_TOOL_PREFIX}{call.name}") as span:
            span.set_attribute(ATTR_TOOL_NAME, call.name)
            span.set_attribute(ATTR_TOOL_ARGS, masked_json(call.args))
            span.set_attribute(ATTR_TOOL_REQUIRES_APPROVAL, call.requires_approval)
            result = await self._call(call, caller, started)
            span.set_attribute(ATTR_TOOL_OK, result.ok)
            span.set_attribute(ATTR_LATENCY_MS, result.latency_ms)
            if not result.ok:
                span.set_attribute(ATTR_TOOL_ERROR, f"{result.error_code}: {result.error}")
                span.set_status(Status(StatusCode.ERROR, result.error_code or "error"))
        log.info(
            "tool_called",
            tool=call.name,
            call_id=call.id,
            ok=result.ok,
            error_code=result.error_code,
            latency_ms=result.latency_ms,
        )
        return result

    async def _call(self, call: ToolCall, caller: ToolCaller | None, started: float) -> ToolResult:
        def fail(code: ToolErrorCode | str, detail: str) -> ToolResult:
            return ToolResult(
                call_id=call.id,
                name=call.name,
                ok=False,
                error=_mask(detail),
                error_code=str(code),
                latency_ms=_elapsed_ms(started),
            )

        try:
            name = ToolName(call.name)
        except ValueError:
            return fail(ToolErrorCode.UNKNOWN_TOOL, f"unknown tool {call.name!r}")
        # defence in depth: the ActionPolicy should already have stopped this call
        if is_dangerous(name.value) and not call.approved_by:
            return fail(ToolErrorCode.APPROVAL_REQUIRED, f"{name.value} needs operator approval")
        try:
            args = TOOL_ARGS[name].model_validate(call.args)
        except ValidationError as exc:
            return fail(ToolErrorCode.INVALID_ARGS, _validation_summary(exc))
        payload = args.model_dump(mode="json", exclude_none=True)
        # crm-mcp scopes records to the caller and verifies the approval token itself
        meta: dict[str, Any] = {}
        if caller is not None:
            meta[META_CALLER] = caller.model_dump(mode="json")
        if call.approved_by:
            meta[META_APPROVAL] = call.approved_by

        try:
            raw = await self._session.call_tool(name.value, payload, meta=meta or None)
        except McpError as exc:
            return fail(ToolErrorCode.INTERNAL, exc.error.message)
        except Exception as exc:  # broken stream, HTTP error, timeout...
            log.warning("tool_transport_error", tool=name.value, error=type(exc).__name__)
            return fail(ToolErrorCode.TRANSPORT, f"{type(exc).__name__}: {exc}")

        if raw.isError:
            code, detail = _parse_error(raw)
            return fail(code, detail)
        try:
            data = _result_data(raw)
        except ValueError as exc:
            return fail(ToolErrorCode.INTERNAL, str(exc))
        return ToolResult(
            call_id=call.id,
            name=call.name,
            ok=True,
            data=data,
            latency_ms=_elapsed_ms(started),
        )


def _elapsed_ms(started: float) -> float:
    return round((perf_counter() - started) * 1000, 2)


def _text_of(result: CallToolResult) -> str:
    return "\n".join(c.text for c in result.content if isinstance(c, TextContent)).strip()


def _parse_error(result: CallToolResult) -> tuple[str, str]:
    text = _FASTMCP_PREFIX.sub("", _text_of(result), count=1)
    if text.startswith(_INPUT_VALIDATION_PREFIX):
        return ToolErrorCode.INVALID_ARGS.value, text[len(_INPUT_VALIDATION_PREFIX) :].strip()
    return split_tool_error(text or "internal: empty error")


def _result_data(result: CallToolResult) -> Any:
    if result.structuredContent is not None:
        return result.structuredContent
    text = _text_of(result)
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"tool returned non-JSON text: {exc.msg}") from exc


# ---------------------------------------------------------------------- connection helpers

SessionFactory = Callable[[], AbstractAsyncContextManager[ClientSession]]


class _SessionOwner:
    """Keeps the MCP transport in one dedicated task.

    anyio task groups inside the transports must be exited by the task that entered them;
    owning them here lets callers open/close the client from different tasks (pytest
    fixtures, FastAPI lifespans, AsyncExitStack).
    """

    def __init__(self, factory: SessionFactory) -> None:
        self._factory = factory
        self._stop = asyncio.Event()
        self._ready: asyncio.Future[ClientSession] | None = None
        self._task: asyncio.Task[None] | None = None

    async def start(self) -> ClientSession:
        loop = asyncio.get_running_loop()
        self._ready = loop.create_future()
        self._task = asyncio.create_task(self._run(), name="crm-mcp-session")
        return await self._ready

    async def _run(self) -> None:
        assert self._ready is not None
        try:
            async with self._factory() as session:
                self._ready.set_result(session)
                await self._stop.wait()
        except BaseException as exc:
            if not self._ready.done():
                self._ready.set_exception(exc)
                return
            raise

    async def stop(self) -> None:
        self._stop.set()
        if self._task is not None:
            try:
                await self._task
            except Exception as exc:  # transport already broken; nothing left to clean
                log.warning("crm_mcp_close_error", error=type(exc).__name__)


@asynccontextmanager
async def _memory_session(server: FastMCP, timeout_s: float) -> AsyncIterator[ClientSession]:
    from mcp.shared.memory import create_connected_server_and_client_session

    async with create_connected_server_and_client_session(
        server, read_timeout_seconds=timedelta(seconds=timeout_s)
    ) as session:
        yield session


@asynccontextmanager
async def _http_session(
    url: str, timeout_s: float, token: str | None
) -> AsyncIterator[ClientSession]:
    import httpx
    from mcp.client.streamable_http import streamable_http_client

    headers = {"Authorization": f"Bearer {token}"} if token else None
    async with (
        httpx.AsyncClient(headers=headers, timeout=httpx.Timeout(timeout_s)) as http,
        streamable_http_client(url, http_client=http) as (read, write, _get_session_id),
        ClientSession(read, write, read_timeout_seconds=timedelta(seconds=timeout_s)) as session,
    ):
        await session.initialize()
        yield session


@asynccontextmanager
async def _open_session(factory: SessionFactory) -> AsyncIterator[ClientSession]:
    owner = _SessionOwner(factory)
    session = await owner.start()
    try:
        yield session
    finally:
        await owner.stop()


def open_memory_session(
    server: FastMCP, *, timeout_s: float = DEFAULT_TIMEOUT_S
) -> AbstractAsyncContextManager[ClientSession]:
    """Raw in-memory ``ClientSession`` to ``server``; safe to enter/exit from different tasks."""
    return _open_session(lambda: _memory_session(server, timeout_s))


@asynccontextmanager
async def _open(
    settings: Settings | None, server: FastMCP | None, timeout_s: float
) -> AsyncIterator[CRMToolClient]:
    settings = settings or get_settings()
    if server is not None:
        async with open_memory_session(server, timeout_s=timeout_s) as session:
            yield MCPCRMClient(session)
        return
    if settings.crm_mcp_transport == "memory":
        from agentops.mcp_server.server import crm_server_from_settings

        async with (
            crm_server_from_settings(settings) as own_server,
            open_memory_session(own_server, timeout_s=timeout_s) as session,
        ):
            yield MCPCRMClient(session)
        return
    log.info("crm_mcp_connecting", url=settings.crm_mcp_url)
    token = settings.mcp_auth_token.get_secret_value() if settings.mcp_auth_token else None
    async with _open_session(
        lambda: _http_session(settings.crm_mcp_url, timeout_s, token)
    ) as session:
        yield MCPCRMClient(session)


def open_crm_client(
    settings: Settings | None = None,
    *,
    server: FastMCP | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> AbstractAsyncContextManager[CRMToolClient]:
    """Connected ``CRMToolClient``.

    ``server`` given or ``CRM_MCP_TRANSPORT=memory`` -> in-memory transport (a server is built
    on ``DATABASE_URL`` if none is given); otherwise streamable HTTP to ``CRM_MCP_URL``.
    """
    return _open(settings, server, timeout_s)


__all__ = ["DEFAULT_TIMEOUT_S", "MCPCRMClient", "open_crm_client", "open_memory_session"]
