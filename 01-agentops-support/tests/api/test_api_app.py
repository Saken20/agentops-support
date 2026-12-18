from __future__ import annotations

from collections.abc import AsyncIterator

import httpx
import pytest

from agentops.api import app as app_module
from agentops.api.app import ContainerRef, create_app
from agentops.api.container import AppContainer
from agentops.core.config import Settings
from agentops.core.types import EscalationStatus, ToolCall
from tests.api.fakes import TestEnv, build_test_env, make_escalation


@pytest.fixture
async def env(settings: Settings) -> AsyncIterator[TestEnv]:
    e = await build_test_env(settings)
    yield e
    await e.container.aclose()


OPERATOR = ("op1", "test-pass")  # tests/conftest.py TEST_ENV OPERATOR_ACCOUNTS


@pytest.fixture
async def client(env: TestEnv) -> AsyncIterator[httpx.AsyncClient]:
    """Anonymous public client (chat / widget)."""
    transport = httpx.ASGITransport(app=create_app(env.container))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


@pytest.fixture
async def op(env: TestEnv) -> AsyncIterator[httpx.AsyncClient]:
    """Client logged in as operator ``op1``."""
    transport = httpx.ASGITransport(app=create_app(env.container))
    async with httpx.AsyncClient(transport=transport, base_url="http://test", auth=OPERATOR) as c:
        yield c


async def test_health(client: httpx.AsyncClient) -> None:
    r = await client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["llm_provider"] == "fake"
    assert body["llm_model"] == "fake-llm" and body["env"] == "test"


async def test_chat_roundtrip(client: httpx.AsyncClient, env: TestEnv) -> None:
    r = await client.post(
        "/api/chat",
        json={"text": "How long is the review?", "participant_id": "PRT-00001", "language": "en"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["answer"] == "Review takes 10 business days."
    assert body["conversation_id"].startswith("web:")
    assert body["conversation_token"]
    assert body["citations"][0]["article_id"] == "KB-0001-en"
    assert body["usage"][0]["prompt_tokens"] > 0
    state = env.graph.states[0]
    assert state["participant_id"] == "PRT-00001" and state["channel"].value == "web"

    # the token carries conversation + identity on later turns
    again = await client.post(
        "/api/chat", json={"text": "thanks", "conversation_token": body["conversation_token"]}
    )
    assert again.json()["conversation_id"] == body["conversation_id"]
    assert env.graph.states[1]["participant_id"] == "PRT-00001"


async def test_chat_generates_conversation_id(client: httpx.AsyncClient) -> None:
    r = await client.post("/api/chat", json={"text": "hello there"})
    assert r.status_code == 200
    assert r.json()["conversation_id"].startswith("web:")


@pytest.mark.parametrize(
    "payload",
    [
        {"text": ""},
        {"text": "x" * 4001},
        {"text": "hi", "participant_id": "bob"},
        # conversation id and channel are server-side: a client cannot pick them
        {"text": "hi", "conversation_id": "tg:555"},
        {"text": "hi", "channel": "telegram"},
        {"text": "hi", "unknown": 1},
    ],
)
async def test_chat_validation(client: httpx.AsyncClient, payload: dict[str, object]) -> None:
    assert (await client.post("/api/chat", json=payload)).status_code == 422


async def test_chat_token_cannot_be_forged_or_switch_identity(
    client: httpx.AsyncClient, env: TestEnv
) -> None:
    first = (
        await client.post("/api/chat", json={"text": "hi", "participant_id": "PRT-00001"})
    ).json()
    token = first["conversation_token"]
    forged = token[:-4] + ("0000" if not token.endswith("0000") else "1111")
    r = await client.post("/api/chat", json={"text": "hi", "conversation_token": forged})
    assert r.status_code == 401
    r = await client.post(
        "/api/chat",
        json={"text": "hi", "conversation_token": token, "participant_id": "PRT-00002"},
    )
    assert r.status_code == 403
    assert all(s["participant_id"] == "PRT-00001" for s in env.graph.states)


async def test_chat_demo_login_can_be_disabled(env: TestEnv) -> None:
    env.container.security.demo_login = False
    transport = httpx.ASGITransport(app=create_app(env.container))
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
        r = await c.post("/api/chat", json={"text": "hi", "participant_id": "PRT-00002"})
        assert r.status_code == 403
        assert (await c.post("/api/chat", json={"text": "hi"})).status_code == 200


async def test_operator_endpoints_require_login(client: httpx.AsyncClient, env: TestEnv) -> None:
    esc = make_escalation(
        pending=[ToolCall(name="delete_application", args={"application_id": "APP-000001"})]
    )
    await env.store.submit(esc)
    for method, url in [
        ("GET", "/api/escalations"),
        ("GET", f"/api/escalations/{esc.id}"),
        ("POST", f"/api/escalations/{esc.id}/approve"),
        ("GET", "/api/training-examples"),
        ("GET", "/panel/"),
    ]:
        r = await client.request(method, url)
        assert r.status_code == 401, url
        assert r.headers["www-authenticate"].startswith("Basic")
    bad = await client.post(f"/api/escalations/{esc.id}/approve", auth=("op1", "wrong"))
    assert bad.status_code == 401
    assert env.crm.calls == []


async def test_operator_write_rejects_cross_site(op: httpx.AsyncClient, env: TestEnv) -> None:
    esc = make_escalation(
        pending=[ToolCall(name="delete_application", args={"application_id": "APP-000001"})]
    )
    await env.store.submit(esc)
    for headers in ({"Origin": "http://evil.example"}, {"Sec-Fetch-Site": "cross-site"}):
        r = await op.post(f"/api/escalations/{esc.id}/approve", headers=headers)
        assert r.status_code == 403
    assert env.crm.calls == []
    same = await op.post(f"/api/escalations/{esc.id}/approve", headers={"Origin": "http://test"})
    assert same.status_code == 200


async def test_escalation_api_flow(
    client: httpx.AsyncClient, op: httpx.AsyncClient, env: TestEnv
) -> None:
    r = await client.post("/api/chat", json={"text": "Позовите оператора"})
    esc_id = r.json()["escalation_id"]
    token = r.json()["conversation_token"]
    cid = r.json()["conversation_id"]
    assert r.json()["escalated"] is True

    listed = (await op.get("/api/escalations")).json()
    assert [e["id"] for e in listed] == [esc_id]
    assert (await op.get(f"/api/escalations/{esc_id}")).json()["reason"] == "human_request"

    r = await op.post(f"/api/escalations/{esc_id}/take_over")
    assert r.status_code == 200 and r.json()["escalation"]["status"] == "taken_over"
    # operator identity is the login, never a body field
    assert await env.store.get_operator(esc_id) == "op1"

    # while taken over the agent stays silent
    r = await client.post("/api/chat", json={"conversation_token": token, "text": "алло?"})
    assert r.json()["handoff"] is True and r.json()["answer"] == ""

    r = await op.post(f"/api/escalations/{esc_id}/reply", json={"text": "Я здесь"})
    assert r.json()["sent_text"] == "Я здесь"
    spoof = await op.post(
        f"/api/escalations/{esc_id}/reply", json={"operator": "mallory", "text": "x"}
    )
    assert spoof.status_code == 422

    r = await op.post(f"/api/escalations/{esc_id}/edit", json={"text": "Итоговый ответ"})
    assert r.status_code == 200
    assert r.json()["training_example"]["kind"] == "edited"
    assert r.json()["training_example"]["operator"] == "op1"

    # answered: further edits conflict
    r = await op.post(f"/api/escalations/{esc_id}/edit", json={"text": "again"})
    assert r.status_code == 409

    r = await op.post(f"/api/escalations/{esc_id}/close")
    assert r.json()["escalation"]["status"] == "closed"
    assert (await op.get("/api/escalations", params={"status": "closed"})).json()[0]["id"] == esc_id

    examples = (await op.get("/api/training-examples")).json()
    assert [e["operator_answer"] for e in examples] == ["Итоговый ответ"]

    # operator replies are readable only with the conversation's own token
    url = f"/api/conversations/{cid}/messages"
    assert (await client.get(url)).status_code == 401
    other = (await client.post("/api/chat", json={"text": "hi"})).json()["conversation_token"]
    assert (await client.get(url, headers={"X-Conversation-Token": other})).status_code == 403
    auth = {"X-Conversation-Token": token}
    msgs = (await client.get(url, headers=auth)).json()
    assert [m["text"] for m in msgs][-2:] == ["Я здесь", "Итоговый ответ"]
    after = msgs[-2]["created_at"]
    newer = (await client.get(url, params={"after": after}, headers=auth)).json()
    assert [m["text"] for m in newer] == ["Итоговый ответ"]


async def test_approve_with_pending_tool(op: httpx.AsyncClient, env: TestEnv) -> None:
    esc = make_escalation(
        pending=[ToolCall(name="delete_application", args={"application_id": "APP-000001"})]
    )
    await env.store.submit(esc)
    r = await op.post(f"/api/escalations/{esc.id}/approve")
    assert r.status_code == 200
    body = r.json()
    assert body["escalation"]["status"] == EscalationStatus.APPROVED.value
    assert body["tool_results"][0]["ok"] is True
    assert env.crm.calls[0].approved_by == "op1"


async def test_reject_and_edit_never_run_pending_tools(op: httpx.AsyncClient, env: TestEnv) -> None:
    pending = [ToolCall(name="delete_application", args={"application_id": "APP-000001"})]
    edited, rejected = make_escalation(pending=pending), make_escalation(pending=pending)
    await env.store.submit(edited)
    await env.store.submit(rejected)
    r = await op.post(f"/api/escalations/{edited.id}/edit", json={"text": "Не можем отозвать."})
    assert r.status_code == 200 and r.json()["tool_results"] == []
    r = await op.post(f"/api/escalations/{rejected.id}/reject")
    assert r.status_code == 200
    assert r.json()["escalation"]["status"] == EscalationStatus.REJECTED.value
    assert r.json()["sent_text"]
    assert env.crm.calls == []


async def test_escalation_404s(op: httpx.AsyncClient) -> None:
    assert (await op.get("/api/escalations/esc_x")).status_code == 404
    r = await op.post("/api/escalations/esc_x/approve")
    assert r.status_code == 404


async def test_widget_and_static(client: httpx.AsyncClient) -> None:
    r = await client.get("/widget")
    assert r.status_code == 200 and "agentops-chat" in r.text
    assert "PRT-00001" in r.text
    js = await client.get("/static/widget.js")
    assert js.status_code == 200 and "/api/chat" in js.text
    assert len(js.text.splitlines()) < 200
    assert (await client.get("/static/widget.css")).status_code == 200
    assert (await client.get("/panel/static/panel.css")).status_code == 200
    root = await client.get("/")
    assert root.status_code in (302, 307) and root.headers["location"] == "/widget"


async def test_lifespan_creates_and_closes_container(
    env: TestEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    closed: list[bool] = []

    async def fake_create(
        cls: type[AppContainer], /, *args: object, **kwargs: object
    ) -> AppContainer:
        return env.container

    async def fake_close() -> None:
        closed.append(True)

    monkeypatch.setattr(AppContainer, "create", classmethod(fake_create))
    monkeypatch.setattr(env.container, "aclose", fake_close)
    app = create_app()
    ref: ContainerRef = app.state.container_ref
    with pytest.raises(RuntimeError):
        ref.get()
    async with app.router.lifespan_context(app):
        assert ref.get() is env.container
        assert ref.escalations is env.container.escalations  # attribute proxy
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
            assert (await c.get("/health")).status_code == 200
    assert closed == [True]
    with pytest.raises(RuntimeError):
        ref.get()


def test_app_version_is_string() -> None:
    assert isinstance(app_module._app_version(), str)
