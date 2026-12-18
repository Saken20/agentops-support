"""crm-mcp server over a raw in-memory MCP ClientSession (wire format as any MCP client sees it)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from mcp import ClientSession
from mcp.server.fastmcp import FastMCP
from mcp.shared.memory import create_connected_server_and_client_session
from mcp.types import CallToolResult, TextContent
from pydantic import SecretStr
from starlette.testclient import TestClient

from agentops.core.approval import ApprovalSigner
from agentops.core.config import Settings
from agentops.core.datasets import CRMSeed
from agentops.core.domain import ParticipantPublic
from agentops.core.tools import META_APPROVAL, META_CALLER, TOOL_ARGS, ToolName, split_tool_error
from agentops.core.types import ToolCall
from agentops.crm import CRMRepository
from agentops.mcp_client import open_memory_session
from agentops.mcp_server import (
    DANGEROUS_PREFIX,
    SERVER_NAME,
    build_http_app,
    build_server,
    build_server_from_settings,
    crm_server_from_settings,
)

PII_FIELDS = ("iin", "bin", "phone", "email", "telegram_id")


@pytest.fixture
async def session(crm_server: FastMCP) -> AsyncIterator[ClientSession]:
    # task-safe wrapper: pytest-asyncio tears fixtures down in a different task
    async with open_memory_session(crm_server) as s:
        yield s


def _error(result: CallToolResult) -> tuple[str, str]:
    assert result.isError
    text = "".join(c.text for c in result.content if isinstance(c, TextContent))
    # FastMCP prefixes "Error executing tool <name>: "
    _, _, ours = text.partition(": ")
    return split_tool_error(ours)


async def _call(session: ClientSession, name: str, args: dict[str, Any]) -> CallToolResult:
    return await session.call_tool(name, args)


# ----------------------------------------------------------------------------- catalogue


async def test_server_name_and_tool_catalogue(session: ClientSession, crm_server: FastMCP) -> None:
    assert crm_server.name == SERVER_NAME
    tools = {t.name: t for t in (await session.list_tools()).tools}
    assert set(tools) == {t.value for t in ToolName}
    for name, tool in tools.items():
        # advertised schema == the shared args model, so LLM and server agree on the contract
        assert tool.inputSchema == TOOL_ARGS[ToolName(name)].model_json_schema()
        assert tool.annotations is not None


async def test_dangerous_tools_are_marked(session: ClientSession) -> None:
    tools = {t.name: t for t in (await session.list_tools()).tools}
    for name in ("create_payment", "delete_application"):
        tool = tools[name]
        assert tool.annotations is not None and tool.annotations.destructiveHint is True
        assert (tool.description or "").startswith(DANGEROUS_PREFIX)
        assert tool.meta == {"dangerous": True}
    safe = tools["get_application_status"]
    assert safe.annotations is not None
    assert safe.annotations.destructiveHint is False and safe.annotations.readOnlyHint is True
    assert not (safe.description or "").startswith(DANGEROUS_PREFIX)


# ----------------------------------------------------------------------------- reads


async def test_get_application_status_by_id_and_participant(session: ClientSession) -> None:
    res = await _call(session, "get_application_status", {"application_id": "APP-000002"})
    assert not res.isError
    assert res.structuredContent is not None
    assert res.structuredContent["status"] == "needs_info"
    assert res.structuredContent["status_comment"] == "missing charter"
    assert res.structuredContent["created_at"].endswith("Z")
    # text block carries the same JSON for clients without structured content support
    text = "".join(c.text for c in res.content if isinstance(c, TextContent))
    assert json.loads(text) == res.structuredContent

    res = await _call(session, "get_application_status", {"participant_id": "PRT-00001"})
    assert res.structuredContent is not None and res.structuredContent["id"] == "APP-000001"


async def test_get_application_status_errors(session: ClientSession) -> None:
    code, detail = _error(
        await _call(session, "get_application_status", {"application_id": "APP-999999"})
    )
    assert (code, detail) == ("not_found", "application APP-999999")

    code, _ = _error(
        await _call(session, "get_application_status", {"participant_id": "PRT-09999"})
    )
    assert code == "not_found"

    # exactly-one-key rule is enforced server-side for any MCP client
    code, detail = _error(
        await _call(
            session,
            "get_application_status",
            {"application_id": "APP-000001", "participant_id": "PRT-00001"},
        )
    )
    assert code == "invalid_args" and "exactly one" in detail
    code, _ = _error(await _call(session, "get_application_status", {}))
    assert code == "invalid_args"


async def test_check_payment_status(session: ClientSession) -> None:
    res = await _call(session, "check_payment_status", {"participant_id": "PRT-00001"})
    assert res.structuredContent == {
        "items": [
            {
                "id": "PAY-000002",
                "application_id": "APP-000001",
                "amount_kzt": 50000,
                "status": "pending",
                "created_at": "2026-11-01T09:00:00Z",
                "paid_at": None,
            }
        ]
    }
    empty = await _call(session, "check_payment_status", {"application_id": "APP-000002"})
    assert empty.structuredContent == {"items": []}


async def test_list_free_slots(session: ClientSession) -> None:
    res = await _call(session, "list_free_slots", {"date_from": "2026-12-22"})
    assert res.structuredContent is not None
    items = res.structuredContent["items"]
    assert [(s["id"], s["date"], s["time"]) for s in items] == [
        ("SLOT-0003", "2026-12-22", "15:00:00")
    ]
    code, _ = _error(await _call(session, "list_free_slots", {"date_from": "not-a-date"}))
    assert code == "invalid_args"


async def test_search_participant_never_returns_pii(
    session: ClientSession, mini_crm_seed: CRMSeed
) -> None:
    # searching *by* PII still must not echo any PII back
    for query in ("ivan@example.com", "900101400013", "+77011234567", "tg:1001", "Qazaq"):
        res = await _call(session, "search_participant", {"query": query})
        assert not res.isError, query
        assert res.structuredContent is not None
        items = res.structuredContent["items"]
        assert items, query
        for item in items:
            assert set(item) == set(ParticipantPublic.model_fields)
            ParticipantPublic.model_validate(item)
        blob = json.dumps(res.model_dump(mode="json"), ensure_ascii=False)
        for p in mini_crm_seed.participants:
            for secret in (p.iin, p.bin, p.phone, p.email):
                assert secret not in blob, (query, secret)


async def test_search_participant_short_query_rejected(session: ClientSession) -> None:
    # minLength is part of the advertised schema, so the SDK rejects it before our code
    res = await _call(session, "search_participant", {"query": "a"})
    assert res.isError


# ----------------------------------------------------------------------------- writes


async def test_book_slot_by_date_and_conflict(session: ClientSession) -> None:
    res = await _call(
        session,
        "book_slot",
        {"participant_id": "PRT-00001", "date": "2026-12-22", "time": "15:00"},
    )
    assert res.structuredContent is not None
    assert res.structuredContent["id"] == "SLOT-0003"
    assert res.structuredContent["participant_id"] == "PRT-00001"

    code, _ = _error(
        await _call(session, "book_slot", {"participant_id": "PRT-00002", "slot_id": "SLOT-0003"})
    )
    assert code == "conflict"
    code, _ = _error(await _call(session, "book_slot", {"participant_id": "PRT-00002"}))
    assert code == "invalid_args"


async def test_create_ticket(session: ClientSession) -> None:
    res = await _call(
        session,
        "create_ticket",
        {
            "subject": "Certificate request",
            "description": "Need a residency certificate",
            "category": "documents",
            "participant_id": "PRT-00002",
        },
    )
    assert res.structuredContent is not None
    assert res.structuredContent["id"] == "TCK-000001"
    assert res.structuredContent["category"] == "documents"
    assert res.structuredContent["priority"] == "normal"
    assert res.structuredContent["status"] == "open"


def _approval(signer: ApprovalSigner, name: str, args: dict[str, Any]) -> dict[str, Any]:
    token = signer.approve(ToolCall(name=name, args=args), "op1").approved_by
    return {META_APPROVAL: token}


async def test_dangerous_tools_need_a_signed_approval(
    session: ClientSession, approval_signer: ApprovalSigner
) -> None:
    # any MCP client, not just ours: no token / a bare name / a foreign key -> refused
    pay_args = {"application_id": "APP-000002", "amount_kzt": 7}
    for meta in (
        None,
        {META_APPROVAL: "op1"},
        _approval(ApprovalSigner("other"), "create_payment", pay_args),
    ):
        code, _ = _error(await session.call_tool("create_payment", pay_args, meta=meta))
        assert code == "approval_required"
    pay = await session.call_tool(
        "create_payment", pay_args, meta=_approval(approval_signer, "create_payment", pay_args)
    )
    assert pay.structuredContent is not None and pay.structuredContent["status"] == "pending"
    del_args = {"application_id": "APP-000002", "reason": "user asked"}
    app = await session.call_tool(
        "delete_application",
        del_args,
        meta=_approval(approval_signer, "delete_application", del_args),
    )
    assert app.structuredContent is not None
    assert app.structuredContent["status"] == "withdrawn"
    code, _ = _error(
        await session.call_tool(
            "create_payment", pay_args, meta=_approval(approval_signer, "create_payment", pay_args)
        )
    )
    assert code == "conflict"


async def test_scoped_caller_cannot_touch_foreign_records(
    session: ClientSession, approval_signer: ApprovalSigner
) -> None:
    me = {META_CALLER: {"participant_id": "PRT-00001"}}
    code, _ = _error(
        await session.call_tool("get_application_status", {"application_id": "APP-000002"}, meta=me)
    )
    assert code == "not_found"
    # even an approved dangerous call is scoped to the caller's own applications
    del_args = {"application_id": "APP-000002"}
    meta = me | _approval(approval_signer, "delete_application", del_args)
    code, _ = _error(await session.call_tool("delete_application", del_args, meta=meta))
    assert code == "not_found"
    anon = {META_CALLER: {"participant_id": None}}
    code, _ = _error(
        await session.call_tool("check_payment_status", {"payment_id": "PAY-000001"}, meta=anon)
    )
    assert code == "denied"
    code, _ = _error(
        await session.call_tool(
            "get_application_status",
            {"application_id": "APP-000001"},
            meta={META_CALLER: {"participant_id": "x"}},
        )
    )
    assert code == "denied"  # malformed caller


def test_http_app_requires_bearer_token(crm_server: FastMCP, settings: Settings) -> None:
    cfg = settings.model_copy(update={"mcp_auth_token": SecretStr("s3cret")})
    with TestClient(build_http_app(crm_server, cfg)) as client:
        assert client.get("/health").status_code == 200
        assert client.post("/mcp", json={}).status_code == 401
        bad = client.post("/mcp", json={}, headers={"Authorization": "Bearer nope"})
        assert bad.status_code == 401
    public = settings.model_copy(update={"mcp_host": "0.0.0.0"})
    with pytest.raises(RuntimeError, match="MCP_AUTH_TOKEN"):
        build_http_app(crm_server, public)


async def test_unexpected_exception_becomes_internal(
    crm_repo: CRMRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def boom(*_a: Any, **_k: Any) -> None:
        raise RuntimeError("db exploded with secret 900101400013")

    monkeypatch.setattr(crm_repo, "list_free_slots", boom)
    async with create_connected_server_and_client_session(build_server(crm_repo)) as s:
        code, detail = _error(await s.call_tool("list_free_slots", {}))
    assert code == "internal"
    assert detail == "RuntimeError"  # exception text (could hold PII/SQL) is not leaked


# ----------------------------------------------------------------------------- app wiring


def test_health_route_and_http_app(crm_server: FastMCP) -> None:
    app = crm_server.streamable_http_app()
    with TestClient(app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "server": SERVER_NAME}
    assert crm_server.settings.streamable_http_path == "/mcp"


async def test_build_server_from_settings_seeds_once(
    settings: Settings, tmp_path: Path, mini_crm_seed: CRMSeed
) -> None:
    seed_path = tmp_path / "seed.json"
    seed_path.write_text(mini_crm_seed.model_dump_json(), encoding="utf-8")
    cfg = settings.model_copy(update={"mcp_host": "0.0.0.0", "mcp_port": 9123})

    async with crm_server_from_settings(cfg, seed_path=seed_path) as server:
        assert server.settings.port == 9123
        async with create_connected_server_and_client_session(server) as s:
            res = await s.call_tool("get_application_status", {"application_id": "APP-000003"})
            assert res.structuredContent is not None
            assert res.structuredContent["status"] == "approved"
            signer = ApprovalSigner(cfg.secret("approval_secret"))
            args = {"application_id": "APP-000003"}
            done = await s.call_tool(
                "delete_application", args, meta=_approval(signer, "delete_application", args)
            )
            assert not done.isError

    # second start on the same DB must not re-seed (withdrawal survives)
    server = await build_server_from_settings(cfg, seed_path=seed_path)
    async with create_connected_server_and_client_session(server) as s:
        res = await s.call_tool("get_application_status", {"application_id": "APP-000003"})
        assert res.structuredContent is not None
        assert res.structuredContent["status"] == "withdrawn"


async def test_build_server_without_seed_file(settings: Settings, tmp_path: Path) -> None:
    async with (
        crm_server_from_settings(settings, seed_path=tmp_path / "missing.json") as server,
        create_connected_server_and_client_session(server) as s,
    ):
        res = await s.call_tool("list_free_slots", {})
        assert res.structuredContent == {"items": []}


async def test_build_from_settings_disposes_engine_on_failure(
    settings: Settings, tmp_path: Path
) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        await build_server_from_settings(settings, seed_path=bad)
