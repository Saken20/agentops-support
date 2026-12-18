"""MCPCRMClient end to end over in-memory MCP (and one real streamable-HTTP round trip)."""

from __future__ import annotations

import asyncio
import json
import re
import socket
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import uvicorn
from mcp.server.fastmcp import FastMCP
from mcp.shared.exceptions import McpError
from mcp.types import CallToolResult, ErrorData, TextContent
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import SecretStr

import agentops.mcp_client.client as client_mod
import agentops.mcp_server.server as server_mod
from agentops.core.approval import ApprovalSigner
from agentops.core.config import Settings
from agentops.core.datasets import CRMSeed
from agentops.core.domain import ApplicationStatus
from agentops.core.logging import get_pii_masker, set_pii_masker
from agentops.core.protocols import CRMToolClient
from agentops.core.telemetry import (
    ATTR_LATENCY_MS,
    ATTR_TOOL_ARGS,
    ATTR_TOOL_ERROR,
    ATTR_TOOL_NAME,
    ATTR_TOOL_OK,
    SPAN_TOOL_PREFIX,
)
from agentops.core.tools import ToolName
from agentops.core.types import PIIKind, PIIMatch, ToolCall, ToolCaller, ToolResult
from agentops.crm import CRMRepository
from agentops.mcp_client import MCPCRMClient, open_crm_client


async def call(client: CRMToolClient, name: str, **args: Any) -> ToolResult:
    return await client.call_tool(ToolCall(name=name, args=args))


async def call_as(client: CRMToolClient, caller: ToolCaller, name: str, **args: Any) -> ToolResult:
    return await client.call_tool(ToolCall(name=name, args=args), caller=caller)


# ----------------------------------------------------------------------------- catalogue


async def test_client_implements_protocol(crm_client: CRMToolClient) -> None:
    assert isinstance(crm_client, CRMToolClient)
    assert isinstance(crm_client, MCPCRMClient)


async def test_list_tools_specs_for_llm(crm_client: CRMToolClient) -> None:
    specs = {s.name: s for s in await crm_client.list_tools()}
    assert set(specs) == {t.value for t in ToolName}
    assert {n for n, s in specs.items() if s.dangerous} == {"create_payment", "delete_application"}
    schema = specs["get_application_status"].input_schema
    assert schema["type"] == "object"
    assert schema["properties"]["application_id"]["anyOf"][0]["pattern"] == r"^APP-\d{6}$"
    assert specs["book_slot"].description
    # cached and defensive copy
    again = await crm_client.list_tools()
    again.clear()
    assert len(await crm_client.list_tools()) == len(specs)


# ----------------------------------------------------------------------------- happy paths


async def test_get_application_status(crm_client: CRMToolClient) -> None:
    res = await call(crm_client, "get_application_status", application_id="APP-000001")
    assert res.ok and res.error_code is None
    assert res.name == "get_application_status"
    assert res.data["status"] == ApplicationStatus.UNDER_REVIEW.value
    assert res.data["program"] == "residency"
    assert res.latency_ms > 0


async def test_call_id_is_propagated(crm_client: CRMToolClient) -> None:
    tc = ToolCall(id="tc_fixed", name="list_free_slots", args={})
    res = await crm_client.call_tool(tc)
    assert res.call_id == "tc_fixed"
    assert [s["id"] for s in res.data["items"]] == ["SLOT-0001", "SLOT-0003"]


async def test_payments_slots_ticket_search(crm_client: CRMToolClient) -> None:
    pay = await call(crm_client, "check_payment_status", payment_id="PAY-000001")
    assert pay.ok and pay.data["items"][0]["status"] == "paid"

    booked = await call(
        crm_client, "book_slot", participant_id="PRT-00002", date="2026-12-21", time="10:00"
    )
    assert booked.ok and booked.data["id"] == "SLOT-0001"
    assert booked.data["participant_id"] == "PRT-00002"

    ticket = await call(
        crm_client,
        "create_ticket",
        subject="Question about grant",
        description="When is the deadline?",
        participant_id="PRT-00002",
        conversation_id="tg:42",
    )
    assert ticket.ok and re.fullmatch(r"TCK-\d{6}", ticket.data["id"])

    found = await call(crm_client, "search_participant", query="tg:1001")
    assert found.ok
    assert found.data == {
        "items": [
            {
                "id": "PRT-00001",
                "full_name": "Айгерим Сапарова",
                "company": "Qazaq Robotics",
                "preferred_lang": "kk",
            }
        ]
    }


async def test_search_results_contain_no_pii(
    crm_client: CRMToolClient, mini_crm_seed: CRMSeed
) -> None:
    items = []
    for p in mini_crm_seed.participants:  # searching *by* identifiers echoes none back
        for query in (p.iin, p.email, p.phone):
            res = await call(crm_client, "search_participant", query=query, limit=20)
            assert res.ok and [i["id"] for i in res.data["items"]] == [p.id], query
            items += res.data["items"]
    blob = json.dumps(items, ensure_ascii=False)
    for p in mini_crm_seed.participants:
        for secret in (p.iin, p.bin, p.phone, p.email):
            assert secret not in blob


# ----------------------------------------------------------------------------- error mapping


@pytest.mark.parametrize(
    ("name", "args", "code"),
    [
        ("get_application_status", {"application_id": "APP-999999"}, "not_found"),
        ("book_slot", {"participant_id": "PRT-00001", "slot_id": "SLOT-0002"}, "conflict"),
        ("book_slot", {"participant_id": "PRT-00001", "date": "2030-01-01"}, "conflict"),
        (
            "create_ticket",
            {"subject": "abc", "description": "x" * 5, "participant_id": "PRT-09999"},
            "not_found",
        ),
    ],
)
async def test_business_errors(
    crm_client: CRMToolClient, name: str, args: dict[str, Any], code: str
) -> None:
    res = await call(crm_client, name, **args)
    assert not res.ok and res.data is None
    assert res.error_code == code
    assert res.error and not res.error.startswith("Error executing tool")


@pytest.mark.parametrize(
    "args",
    [
        {},  # no lookup key
        {"application_id": "APP-000001", "participant_id": "PRT-00001"},  # two keys
        {"application_id": "123"},  # bad pattern
        {"application_id": "APP-000001", "drop_table": True},  # unknown arg
    ],
)
async def test_invalid_args_are_caught_client_side(
    crm_client: CRMToolClient, args: dict[str, Any]
) -> None:
    res = await call(crm_client, "get_application_status", **args)
    assert (res.ok, res.error_code) == (False, "invalid_args")


async def test_invalid_args_detail_does_not_echo_input(crm_client: CRMToolClient) -> None:
    res = await call(crm_client, "search_participant", query="9", limit=500)
    assert res.error_code == "invalid_args"
    assert res.error is not None and "500" not in res.error


async def test_unknown_tool(crm_client: CRMToolClient) -> None:
    res = await call(crm_client, "drop_database")
    assert (res.ok, res.error_code) == (False, "unknown_tool")


async def test_dangerous_tool_refused_without_approval(
    crm_client: CRMToolClient, crm_repo: CRMRepository
) -> None:
    for name, args in (
        ("create_payment", {"application_id": "APP-000001", "amount_kzt": 1000}),
        ("delete_application", {"application_id": "APP-000001"}),
    ):
        tc = ToolCall(name=name, args=args, requires_approval=True)
        res = await crm_client.call_tool(tc)
        assert (res.ok, res.error_code) == (False, "approval_required")
    # nothing reached the CRM
    app = await crm_repo.get_application("APP-000001")
    assert app is not None and app.status is ApplicationStatus.UNDER_REVIEW
    assert [p.id for p in await crm_repo.get_payments(application_id="APP-000001")] == [
        "PAY-000002"
    ]


async def test_dangerous_tool_runs_with_operator_approval(
    crm_client: CRMToolClient, crm_repo: CRMRepository, approval_signer: ApprovalSigner
) -> None:
    delete = ToolCall(
        name="delete_application",
        args={"application_id": "APP-000001", "reason": "duplicate"},
        requires_approval=True,
    )
    res = await crm_client.call_tool(
        approval_signer.approve(delete, "operator-1"),
        caller=ToolCaller(participant_id="PRT-00001"),
    )
    assert res.ok and res.data["status"] == "withdrawn"
    pay_call = ToolCall(
        name="create_payment", args={"application_id": "APP-000002", "amount_kzt": 15000}
    )
    pay = await crm_client.call_tool(approval_signer.approve(pay_call, "operator-1"))
    assert pay.ok and pay.data["status"] == "pending" and pay.data["amount_kzt"] == 15000
    app = await crm_repo.get_application("APP-000001")
    assert app is not None and app.status is ApplicationStatus.WITHDRAWN


async def test_forged_or_replayed_approval_is_refused_by_server(
    crm_client: CRMToolClient, crm_repo: CRMRepository, approval_signer: ApprovalSigner
) -> None:
    # a bare operator name is not an approval: crm-mcp itself verifies the HMAC token
    forged = ToolCall(
        name="delete_application", args={"application_id": "APP-000001"}, approved_by="attacker"
    )
    assert (await crm_client.call_tool(forged)).error_code == "approval_required"
    # a token for 15 000 KZT cannot be replayed for another amount
    ok_call = ToolCall(
        name="create_payment", args={"application_id": "APP-000001", "amount_kzt": 15000}
    )
    token = approval_signer.approve(ok_call, "op").approved_by
    replay = ok_call.model_copy(
        update={
            "args": {"application_id": "APP-000001", "amount_kzt": 9_999_999},
            "approved_by": token,
        }
    )
    assert (await crm_client.call_tool(replay)).error_code == "approval_required"
    app = await crm_repo.get_application("APP-000001")
    assert app is not None and app.status is ApplicationStatus.UNDER_REVIEW


async def test_caller_is_scoped_to_own_records(crm_client: CRMToolClient) -> None:
    me = ToolCaller(participant_id="PRT-00001")
    own = await call_as(crm_client, me, "get_application_status", application_id="APP-000001")
    assert own.ok
    for name, args in [
        ("get_application_status", {"application_id": "APP-000002"}),
        ("check_payment_status", {"application_id": "APP-000003"}),
    ]:
        res = await call_as(crm_client, me, name, **args)
        assert res.error_code == "not_found", name  # foreign ids look missing
    pay = await call_as(crm_client, me, "check_payment_status", payment_id="PAY-000001")
    assert pay.ok and pay.data["items"] == []
    other = await call_as(crm_client, me, "get_application_status", participant_id="PRT-00002")
    assert other.error_code == "denied"
    anon = ToolCaller(participant_id=None)
    res = await call_as(crm_client, anon, "get_application_status", application_id="APP-000001")
    assert res.error_code == "denied"
    # end users see a company directory, never names or ids of other people
    found = await call_as(crm_client, anon, "search_participant", query="Qazaq")
    assert found.ok and found.data == {"items": [{"company": "Qazaq Robotics"}]}


# ----------------------------------------------------------------------------- stub sessions


class _StubSession:
    """Minimal ClientSession stand-in for transport-level edge cases."""

    def __init__(self, result: CallToolResult | BaseException) -> None:
        self.result = result
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.metas: list[dict[str, Any] | None] = []

    async def call_tool(
        self, name: str, arguments: dict[str, Any], *, meta: dict[str, Any] | None = None
    ) -> CallToolResult:
        self.calls.append((name, arguments))
        self.metas.append(meta)
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


def _stub_client(result: CallToolResult | BaseException) -> tuple[MCPCRMClient, _StubSession]:
    stub = _StubSession(result)
    return MCPCRMClient(stub), stub  # type: ignore[arg-type]


def _text(text: str, *, is_error: bool = False) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=text)], isError=is_error)


async def test_connection_failure_maps_to_transport() -> None:
    client, _ = _stub_client(ConnectionError("server gone"))
    res = await call(client, "list_free_slots")
    assert (res.ok, res.error_code) == (False, "transport")
    assert "ConnectionError" in (res.error or "")


async def test_mcp_protocol_error_maps_to_internal() -> None:
    client, _ = _stub_client(McpError(ErrorData(code=-32603, message="boom")))
    res = await call(client, "list_free_slots")
    assert (res.error_code, res.error) == ("internal", "boom")


async def test_text_json_fallback_without_structured_content() -> None:
    client, stub = _stub_client(_text('{"items": []}'))
    res = await call(client, "list_free_slots", date_from="2026-12-21")
    assert res.ok and res.data == {"items": []}
    # args are normalised by the shared args model before going on the wire
    assert stub.calls == [("list_free_slots", {"date_from": "2026-12-21", "limit": 5})]


async def test_non_json_text_is_internal_error() -> None:
    client, _ = _stub_client(_text("hello"))
    res = await call(client, "list_free_slots")
    assert (res.ok, res.error_code) == (False, "internal")


async def test_empty_result_is_ok_none() -> None:
    client, _ = _stub_client(CallToolResult(content=[]))
    res = await call(client, "list_free_slots")
    assert res.ok and res.data is None


@pytest.mark.parametrize(
    ("text", "code", "detail"),
    [
        (
            "Error executing tool book_slot: conflict: slot SLOT-0001 is taken",
            "conflict",
            "slot SLOT-0001 is taken",
        ),
        ("Input validation error: 'x' is not valid", "invalid_args", "'x' is not valid"),
        ("something odd", "internal", "something odd"),
        ("", "internal", "empty error"),
    ],
)
async def test_error_text_parsing(text: str, code: str, detail: str) -> None:
    client, _ = _stub_client(_text(text, is_error=True))
    res = await call(client, "book_slot", participant_id="PRT-00001", slot_id="SLOT-0001")
    assert (res.ok, res.error_code, res.error) == (False, code, detail)


# ----------------------------------------------------------------------------- tracing / masking


class _DigitsMasker:
    """Masks any 12-digit run: enough to prove masking is applied, not how it is done."""

    _re = re.compile(r"\d{12}")

    def find(self, text: str) -> list[PIIMatch]:
        return [
            PIIMatch(kind=PIIKind.IIN, start=m.start(), end=m.end(), value=m.group())
            for m in self._re.finditer(text)
        ]

    def mask(self, text: str) -> str:
        return self._re.sub("[IIN]", text)


@pytest.fixture
def local_spans(monkeypatch: pytest.MonkeyPatch) -> Iterator[InMemorySpanExporter]:
    # private provider: the global one may only be set once per process (owned by observability)
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(client_mod, "_tracer", provider.get_tracer("test"))
    yield exporter
    provider.shutdown()


@pytest.fixture
def digits_masker() -> Iterator[_DigitsMasker]:
    previous = get_pii_masker()
    masker = _DigitsMasker()
    set_pii_masker(masker)
    yield masker
    set_pii_masker(previous)


async def test_tool_span_attributes(
    crm_client: CRMToolClient,
    local_spans: InMemorySpanExporter,
    digits_masker: _DigitsMasker,
) -> None:
    await call(crm_client, "search_participant", query="900101400013")
    await call(crm_client, "get_application_status", application_id="APP-999999")

    spans = {s.name: s for s in local_spans.get_finished_spans()}
    ok = spans[f"{SPAN_TOOL_PREFIX}search_participant"].attributes or {}
    assert ok[ATTR_TOOL_NAME] == "search_participant"
    assert ok[ATTR_TOOL_OK] is True
    assert "900101400013" not in str(ok[ATTR_TOOL_ARGS])
    assert "[IIN]" in str(ok[ATTR_TOOL_ARGS])
    assert float(str(ok[ATTR_LATENCY_MS])) > 0

    bad = spans[f"{SPAN_TOOL_PREFIX}get_application_status"]
    attrs = bad.attributes or {}
    assert attrs[ATTR_TOOL_OK] is False
    assert str(attrs[ATTR_TOOL_ERROR]).startswith("not_found:")
    assert not bad.status.is_ok


async def test_error_detail_is_masked(digits_masker: _DigitsMasker) -> None:
    client, _ = _stub_client(_text("not_found: participant with IIN 900101400013", is_error=True))
    res = await call(client, "search_participant", query="ab")
    assert res.error == "participant with IIN [IIN]"


# ----------------------------------------------------------------------------- open_crm_client


async def test_open_crm_client_memory_from_settings(
    settings: Settings,
    tmp_path: Path,
    mini_crm_seed: CRMSeed,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seed_path = tmp_path / "seed.json"
    seed_path.write_text(mini_crm_seed.model_dump_json(), encoding="utf-8")
    monkeypatch.setattr(server_mod, "DEFAULT_SEED_PATH", seed_path)
    assert settings.crm_mcp_transport == "memory"

    async with open_crm_client() as client:  # falls back to get_settings()
        res = await call(client, "check_payment_status", application_id="APP-000003")
        assert res.ok and res.data["items"][0]["id"] == "PAY-000001"


async def test_open_and_close_in_different_tasks(crm_server: FastMCP) -> None:
    cm = open_crm_client(server=crm_server)
    client = await asyncio.create_task(cm.__aenter__())
    assert (await call(client, "list_free_slots")).ok
    # exiting from another task must not trip anyio's cancel-scope ownership check
    await asyncio.create_task(cm.__aexit__(None, None, None))


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.mark.integration
async def test_streamable_http_round_trip(
    crm_repo: CRMRepository, settings: Settings, approval_signer: ApprovalSigner
) -> None:
    """Prod path: McpToolClient -> streamable HTTP + bearer auth -> crm-mcp -> SQLite."""
    port = _free_port()
    cfg = settings.model_copy(
        update={
            "crm_mcp_transport": "http",
            "crm_mcp_url": f"http://127.0.0.1:{port}/mcp",
            "mcp_auth_token": SecretStr("http-test-token"),
        }
    )
    server = server_mod.build_server(
        crm_repo, approvals=approval_signer, host="127.0.0.1", port=port
    )
    app = server_mod.build_http_app(server, cfg)
    uv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    serve_task = asyncio.create_task(uv.serve())
    try:
        for _ in range(200):
            if uv.started:
                break
            await asyncio.sleep(0.02)
        assert uv.started
        async with open_crm_client(cfg) as client:
            assert len(await client.list_tools()) == len(ToolName)
            me = ToolCaller(participant_id="PRT-00001")
            res = await call_as(client, me, "get_application_status", participant_id="PRT-00001")
            assert res.ok and res.data["id"] == "APP-000001"
            res = await call_as(client, me, "get_application_status", application_id="APP-000002")
            assert res.error_code == "not_found"  # caller meta survives the HTTP transport
            delete = approval_signer.approve(
                ToolCall(name="delete_application", args={"application_id": "APP-000001"}), "op"
            )
            assert (await client.call_tool(delete, caller=me)).ok
        no_token = cfg.model_copy(update={"mcp_auth_token": None})
        with pytest.raises(Exception):  # noqa: B017 - 401 surfaces as a transport error
            async with asyncio.timeout(20), open_crm_client(no_token, timeout_s=3) as client:
                await client.list_tools()
    finally:
        uv.should_exit = True
        await serve_task


@pytest.mark.integration
async def test_http_connect_failure_raises(settings: Settings) -> None:
    cfg = settings.model_copy(
        update={"crm_mcp_transport": "http", "crm_mcp_url": f"http://127.0.0.1:{_free_port()}/mcp"}
    )
    with pytest.raises(Exception):  # noqa: B017 - transport-specific error type
        async with asyncio.timeout(20), open_crm_client(cfg, timeout_s=3):
            pass
