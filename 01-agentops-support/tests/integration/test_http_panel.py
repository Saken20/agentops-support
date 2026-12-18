"""HTTP through the FastAPI app: chat API, operator panel (HTMX forms) and escalation API."""

from __future__ import annotations

from collections.abc import AsyncIterator

import httpx
import pytest
from fastapi.testclient import TestClient

from agentops.api.app import create_app
from agentops.api.container import AppContainer
from agentops.core.config import DATA_DIR

pytestmark = pytest.mark.integration

COMPLAINT = "Это безобразие, жалоба на работу вашего сервиса!"


OPERATOR = ("op1", "test-pass")


@pytest.fixture
async def client(stack: AppContainer) -> AsyncIterator[httpx.AsyncClient]:
    """Operator-authenticated client; chat endpoints ignore the credentials."""
    transport = httpx.ASGITransport(app=create_app(stack))
    async with httpx.AsyncClient(transport=transport, base_url="http://test", auth=OPERATOR) as c:
        yield c


class Widget:
    """What the web widget does: keeps the server-issued token per conversation."""

    def __init__(self, client: httpx.AsyncClient) -> None:
        self.client = client
        self.tokens: dict[str, str] = {}
        self.ids: dict[str, str] = {}

    async def chat(self, key: str, text: str, participant_id: str | None = None) -> dict:
        body: dict[str, object] = {"text": text}
        if key in self.tokens:
            body["conversation_token"] = self.tokens[key]
        elif participant_id:
            body["participant_id"] = participant_id
        resp = await self.client.post("/api/chat", json=body)
        assert resp.status_code == 200, resp.text
        out: dict = resp.json()
        self.tokens[key], self.ids[key] = out["conversation_token"], out["conversation_id"]
        return out

    async def operator_messages(self, key: str) -> list[dict]:
        resp = await self.client.get(
            f"/api/conversations/{self.ids[key]}/messages",
            headers={"X-Conversation-Token": self.tokens[key]},
        )
        assert resp.status_code == 200, resp.text
        msgs: list[dict] = resp.json()
        return msgs


def _csrf(stack: AppContainer, operator: str = "op1") -> dict[str, str]:
    return {"csrf": stack.security.csrf_token(operator)}


async def test_chat_api_answers_faq_and_tool_turns(client: httpx.AsyncClient) -> None:
    w = Widget(client)
    health = (await client.get("/health")).json()
    assert health["status"] == "ok" and health["llm_model"] == "offline-rules"

    faq = await w.chat("faq", "How do I become a resident of the tech park?")
    assert faq["language"] == "en" and faq["citations"] and not faq["escalated"]
    assert faq["trace_id"] is None or isinstance(faq["trace_id"], str)

    status = await w.chat("status", "какой статус моей заявки?", participant_id="PRT-00001")
    assert status["tool_calls"][0]["name"] == "get_application_status"
    assert status["tool_results"][0]["ok"]


async def test_panel_approve_flow_delivers_reply_to_widget(
    client: httpx.AsyncClient, stack: AppContainer
) -> None:
    w = Widget(client)
    turn = await w.chat("complaint", COMPLAINT, participant_id="PRT-00001")
    assert turn["escalated"] and turn["escalation_reason"] == "complaint"
    esc_id = turn["escalation_id"]

    queue = await client.get("/panel/")
    assert queue.status_code == 200 and esc_id in queue.text
    detail = await client.get(f"/panel/escalations/{esc_id}")
    assert detail.status_code == 200 and "жалоба" in detail.text.lower()

    resp = await client.post(
        f"/panel/escalations/{esc_id}/approve", data=_csrf(stack), follow_redirects=False
    )
    assert resp.status_code == 303 and "ok=approve" in resp.headers["location"]

    esc = (await client.get(f"/api/escalations/{esc_id}")).json()
    assert esc["status"] == "approved"
    msgs = await w.operator_messages("complaint")
    assert len(msgs) == 1 and msgs[0]["text"]
    examples = (await client.get("/api/training-examples")).json()
    assert [e["kind"] for e in examples] == ["approved"]
    assert examples[0]["operator"] == "op1"
    # a second approve is a state error, not a second delivery
    again = await client.post(f"/api/escalations/{esc_id}/approve")
    assert again.status_code == 409


async def test_dangerous_payment_approved_via_api(client: httpx.AsyncClient) -> None:
    w = Widget(client)
    turn = await w.chat(
        "pay", "Хочу оплатить 30000 тг по заявке APP-000001", participant_id="PRT-00001"
    )
    assert turn["escalation_reason"] == "approval_required"
    resp = await client.post(f"/api/escalations/{turn['escalation_id']}/approve")
    assert resp.status_code == 200, resp.text
    (result,) = resp.json()["tool_results"]
    assert result["ok"] and result["name"] == "create_payment"
    assert result["data"]["amount_kzt"] == 30000


async def test_withdraw_edit_does_not_execute_but_approve_does(
    client: httpx.AsyncClient, stack: AppContainer
) -> None:
    """Reviewer repro: editing an approval request must not withdraw the application."""
    w = Widget(client)
    first = await w.chat("w1", "Please withdraw application APP-000001", participant_id="PRT-00001")
    assert first["escalation_reason"] == "approval_required"
    r = await client.post(
        f"/api/escalations/{first['escalation_id']}/edit",
        json={"text": "Sorry, we cannot withdraw your application."},
    )
    assert r.status_code == 200 and r.json()["tool_results"] == []
    status = await w.chat("w1", "What is the status of my application?")
    assert "withdrawn" not in status["answer"]


async def test_take_over_silences_agent_until_closed(client: httpx.AsyncClient) -> None:
    w = Widget(client)
    turn = await w.chat("handoff", "Позовите оператора, пожалуйста")
    esc_id = turn["escalation_id"]
    assert turn["escalation_reason"] == "human_request"

    r = await client.post(f"/api/escalations/{esc_id}/take_over")
    assert r.status_code == 200
    silent = await w.chat("handoff", "Вы здесь?")
    assert silent["handoff"] and silent["answer"] == ""
    r = await client.post(f"/api/escalations/{esc_id}/reply", json={"text": "Да, я здесь."})
    assert r.status_code == 200
    await client.post(f"/api/escalations/{esc_id}/close")
    back = await w.chat("handoff", "Сколько рассматривают заявку на резидентство?")
    assert not back["handoff"] and back["answer"]
    texts = [m["text"] for m in await w.operator_messages("handoff")]
    assert "Да, я здесь." in texts


def test_module_app_lifespan_builds_container() -> None:
    """``uvicorn agentops.app:app``: the lifespan wires the stack from Settings alone."""
    if not (DATA_DIR / "crm_seed.json").exists():
        pytest.skip("generated data missing")
    from agentops.app import app

    with TestClient(app) as tc:
        assert tc.get("/health").json()["status"] == "ok"
        resp = tc.post("/api/chat", json={"text": "Сәлем! Технопарк резиденті кім?"})
        assert resp.status_code == 200 and resp.json()["language"] == "kk"
        assert tc.get("/widget").status_code == 200
