"""End-to-end over the real AppContainer wiring: offline LLM, in-memory MCP, SQLite, fakeredis."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest

from agentops.core.config import Settings, reset_settings_cache
from agentops.core.datasets import CRMSeed, KBArticle, write_jsonl
from agentops.core.types import Language

pytest.importorskip("agentops.agents.graph")
pytest.importorskip("agentops.agents.offline")
pytest.importorskip("agentops.mcp_client")

from agentops.agents.offline import build_offline_llm
from agentops.api.app import create_app
from agentops.api.container import AppContainer

pytestmark = pytest.mark.integration


@pytest.fixture
async def container(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    sample_kb: list[KBArticle],
    mini_crm_seed: CRMSeed,
) -> AsyncIterator[AppContainer]:
    kb_dir = tmp_path / "kb"
    for lang in Language:
        write_jsonl(kb_dir / f"{lang.value}.jsonl", [a for a in sample_kb if a.lang is lang])
    monkeypatch.setenv("KB_DIR", str(kb_dir))
    reset_settings_cache()
    from agentops.core.config import get_settings

    settings: Settings = get_settings()
    from agentops.crm.db import create_engine, create_session_factory, init_db
    from agentops.crm.seed import load_seed

    engine = create_engine(settings.database_url)
    await init_db(engine)
    await load_seed(create_session_factory(engine), mini_crm_seed)
    await engine.dispose()

    c = await AppContainer.create(settings, llm=build_offline_llm())
    try:
        yield c
    finally:
        await c.aclose()


OPERATOR = ("op1", "test-pass")


async def test_full_turns_and_operator_flow(container: AppContainer) -> None:
    assert container.deps is not None and container.graph is not None
    transport = httpx.ASGITransport(app=create_app(container))
    async with (
        httpx.AsyncClient(transport=transport, base_url="http://t") as client,
        httpx.AsyncClient(transport=transport, base_url="http://t", auth=OPERATOR) as op,
    ):
        faq = (
            await client.post(
                "/api/chat",
                json={
                    "text": "Технопарк резиденті қалай болуға болады?",
                    "participant_id": "PRT-00001",
                },
            )
        ).json()
        assert faq["language"] == "kk"
        assert faq["intent"] == "faq"
        token, cid = faq["conversation_token"], faq["conversation_id"]

        status = (
            await client.post(
                "/api/chat",
                json={"conversation_token": token, "text": "Какой статус моей заявки?"},
            )
        ).json()
        assert status["intent"] == "application_status"
        assert any(c["name"] == "get_application_status" for c in status["tool_calls"])

        complaint = (
            await client.post(
                "/api/chat",
                json={"conversation_token": token, "text": "Это ужасно, я хочу подать жалобу!"},
            )
        ).json()
        assert complaint["escalated"] is True
        esc_id = complaint["escalation_id"]

        r = await op.post(f"/api/escalations/{esc_id}/approve")
        assert r.status_code in (200, 409), r.text
        if r.status_code == 409:  # no draft from the offline LLM: send an edit instead
            r = await op.post(f"/api/escalations/{esc_id}/edit", json={"text": "Разберёмся"})
            assert r.status_code == 200
        msgs = (
            await client.get(
                f"/api/conversations/{cid}/messages", headers={"X-Conversation-Token": token}
            )
        ).json()
        assert len(msgs) == 1

        page = await op.get(f"/panel/escalations/{esc_id}")
        assert page.status_code == 200 and "Какой статус моей заявки?" in page.text


async def _application_status(container: AppContainer, app_id: str) -> str:
    from agentops.core.types import ToolCall

    assert container.crm is not None
    res = await container.crm.call_tool(
        ToolCall(name="get_application_status", args={"application_id": app_id})
    )
    assert res.ok
    return str(res.data["status"])


async def test_dangerous_action_needs_logged_in_operator_approval(
    container: AppContainer,
) -> None:
    """Real wiring: policy -> escalation -> signed approval verified by crm-mcp itself."""
    transport = httpx.ASGITransport(app=create_app(container))
    async with (
        httpx.AsyncClient(transport=transport, base_url="http://t") as client,
        httpx.AsyncClient(transport=transport, base_url="http://t", auth=OPERATOR) as op,
    ):
        # another participant's application: even an operator approval cannot touch it,
        # because crm-mcp scopes the call to the requesting participant
        foreign = (
            await client.post(
                "/api/chat",
                json={
                    "text": "Please withdraw application APP-000002",
                    "participant_id": "PRT-00001",
                },
            )
        ).json()
        if foreign["escalation_id"]:
            r = await op.post(f"/api/escalations/{foreign['escalation_id']}/approve")
            assert all(not t["ok"] for t in r.json().get("tool_results", []))
        assert await _application_status(container, "APP-000002") != "withdrawn"

        turn = (
            await client.post(
                "/api/chat",
                json={
                    "text": "Please withdraw application APP-000001",
                    "participant_id": "PRT-00001",
                },
            )
        ).json()
        assert turn["escalation_reason"] == "approval_required", turn
        esc_id = turn["escalation_id"]

        # an anonymous caller cannot approve, and editing the draft runs nothing
        assert (await client.post(f"/api/escalations/{esc_id}/approve")).status_code == 401
        assert await _application_status(container, "APP-000001") != "withdrawn"

        r = await op.post(f"/api/escalations/{esc_id}/approve")
        assert r.status_code == 200, r.text
        assert r.json()["tool_results"][0]["ok"] is True
        assert await _application_status(container, "APP-000001") == "withdrawn"
        assert await _application_status(container, "APP-000002") != "withdrawn"


async def test_edit_of_approval_request_does_not_execute(container: AppContainer) -> None:
    transport = httpx.ASGITransport(app=create_app(container))
    async with (
        httpx.AsyncClient(transport=transport, base_url="http://t") as client,
        httpx.AsyncClient(transport=transport, base_url="http://t", auth=OPERATOR) as op,
    ):
        turn = (
            await client.post(
                "/api/chat",
                json={
                    "text": "Please withdraw application APP-000001",
                    "participant_id": "PRT-00001",
                },
            )
        ).json()
        esc_id = turn["escalation_id"]
        r = await op.post(
            f"/api/escalations/{esc_id}/edit",
            json={"text": "Sorry, we cannot withdraw your application."},
        )
        assert r.status_code == 200 and r.json()["tool_results"] == []
        assert "withdrawn" not in r.json()["sent_text"]
        assert await _application_status(container, "APP-000001") != "withdrawn"
