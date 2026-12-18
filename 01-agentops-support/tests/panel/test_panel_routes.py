from __future__ import annotations

from collections.abc import AsyncIterator

import httpx
import pytest

from agentops.api.app import create_app
from agentops.core.config import Settings
from agentops.core.types import EscalationStatus, Message, Role, ToolCall
from agentops.panel.i18n import parse_ui_lang
from tests.api.fakes import TestEnv, build_test_env, make_escalation


@pytest.fixture
async def env(settings: Settings) -> AsyncIterator[TestEnv]:
    e = await build_test_env(settings)
    yield e
    await e.container.aclose()


OPERATOR = ("op1", "test-pass")


@pytest.fixture
async def client(env: TestEnv) -> AsyncIterator[httpx.AsyncClient]:
    """Logged in as ``op1`` (HTTP Basic, OPERATOR_ACCOUNTS from tests/conftest.py)."""
    transport = httpx.ASGITransport(app=create_app(env.container))
    async with httpx.AsyncClient(transport=transport, base_url="http://test", auth=OPERATOR) as c:
        yield c


def form(env: TestEnv, operator: str = "op1", **data: str) -> dict[str, str]:
    """Form fields as the rendered page posts them (with the operator's CSRF token)."""
    return {"csrf": env.container.security.csrf_token(operator), **data}


async def _submit(env: TestEnv, **kw: object) -> str:
    esc = make_escalation(**kw)  # type: ignore[arg-type]
    await env.memory.append(esc.conversation_id, Message(role=Role.USER, content="Ужасный сервис"))
    esc_id: str = await env.store.submit(esc)
    return esc_id


async def test_queue_lists_open_escalations(client: httpx.AsyncClient, env: TestEnv) -> None:
    esc_id = await _submit(env)
    r = await client.get("/panel/")
    assert r.status_code == 200
    assert esc_id in r.text
    assert "Панель оператора" in r.text  # default UI language ru
    assert 'hx-trigger="every 5s"' in r.text

    partial = await client.get("/panel/partials/queue")
    assert esc_id in partial.text and "<html" not in partial.text

    await env.store.close(esc_id)
    assert esc_id not in (await client.get("/panel/")).text
    assert esc_id in (await client.get("/panel/?status=all")).text


async def test_ui_language_switch_is_remembered(client: httpx.AsyncClient) -> None:
    r = await client.get("/panel/?ui=kk")
    assert "Оператор панелі" in r.text
    assert r.cookies.get("ui_lang") == "kk"
    r = await client.get("/panel/")  # cookie jar keeps kk
    assert "Оператор панелі" in r.text
    r = await client.get("/panel/?ui=en")
    assert "Operator panel" in r.text
    assert parse_ui_lang("xx").value == "ru"


async def test_detail_shows_summary_dialog_draft_tools(
    client: httpx.AsyncClient, env: TestEnv
) -> None:
    call = ToolCall(name="create_payment", args={"application_id": "APP-000001"})
    esc_id = await _submit(env, pending=[call])
    r = await client.get(f"/panel/escalations/{esc_id}")
    assert r.status_code == 200
    text = r.text
    assert "Пользователь жалуется" in text  # summary
    assert "Ужасный сервис" in text  # dialog from memory
    assert "Здравствуйте! Мы разберёмся." in text  # draft
    assert "create_payment" in text and "APP-000001" in text
    assert "/approve" in text and "/take_over" in text


async def test_detail_not_found(client: httpx.AsyncClient) -> None:
    r = await client.get("/panel/escalations/esc_none")
    assert r.status_code == 200 and "404" in r.text


async def test_approve_via_form(client: httpx.AsyncClient, env: TestEnv) -> None:
    esc_id = await _submit(env)
    r = await client.post(f"/panel/escalations/{esc_id}/approve", data=form(env))
    assert r.status_code == 303
    assert r.headers["location"].endswith(f"/panel/escalations/{esc_id}?ok=approve")
    got = await env.store.get(esc_id)
    assert got is not None and got.status is EscalationStatus.APPROVED
    assert await env.store.get_operator(esc_id) == "op1"

    page = await client.get(r.headers["location"])
    assert "approve" in page.text and "op1" in page.text

    # second approve is rejected with a flash error, not a 500
    r = await client.post(f"/panel/escalations/{esc_id}/approve", data=form(env))
    assert r.status_code == 303 and "error=" in r.headers["location"]


async def test_edit_via_form_saves_training_example(
    client: httpx.AsyncClient, env: TestEnv, settings: Settings
) -> None:
    esc_id = await _submit(env)
    r = await client.post(
        f"/panel/escalations/{esc_id}/edit",
        data=form(env, text="Исправленный ответ оператора"),
    )
    assert r.status_code == 303
    (ex,) = await env.store.list_training_examples("edited")
    assert ex.operator_answer == "Исправленный ответ оператора" and ex.operator == "op1"
    assert settings.training_examples_path.exists()

    training = await client.get("/panel/training")
    assert "Исправленный ответ оператора" in training.text


async def test_take_over_reply_close_via_forms(client: httpx.AsyncClient, env: TestEnv) -> None:
    esc_id = await _submit(env)
    client.auth = ("op2", "test-pass")
    client.cookies.set("operator", "spoofed")  # cookies carry no identity
    r = await client.post(f"/panel/escalations/{esc_id}/take_over", data=form(env, "op2"))
    assert r.status_code == 303
    assert await env.store.get_operator(esc_id) == "op2"

    page = await client.get(f"/panel/escalations/{esc_id}")
    assert 'hx-trigger="every 3s"' in page.text  # live dialog while taken over

    r = await client.post(
        f"/panel/escalations/{esc_id}/reply", data=form(env, "op2", text="Добрый день!")
    )
    assert r.status_code == 303 and "ok=reply" in r.headers["location"]
    dialog = await client.get(f"/panel/partials/escalations/{esc_id}/dialog")
    assert "Добрый день!" in dialog.text and "operator" in dialog.text

    r = await client.post(f"/panel/escalations/{esc_id}/close", data=form(env, "op2"))
    got = await env.store.get(esc_id)
    assert got is not None and got.status is EscalationStatus.CLOSED


async def test_actions_on_missing_escalation(client: httpx.AsyncClient, env: TestEnv) -> None:
    r = await client.post("/panel/escalations/esc_none/take_over", data=form(env))
    assert r.status_code == 303 and "error=not%20found" in r.headers["location"]
    dialog = await client.get("/panel/partials/escalations/esc_none/dialog")
    assert dialog.status_code == 200


async def test_unexpected_action_failure_shows_flash(
    client: httpx.AsyncClient, env: TestEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    esc_id = await _submit(env)

    async def boom(*args: object, **kwargs: object) -> None:
        raise RuntimeError("db down")

    monkeypatch.setattr(env.container.actions, "take_over", boom)
    r = await client.post(f"/panel/escalations/{esc_id}/take_over", data=form(env))
    assert r.status_code == 303
    assert "error=take_over%20failed%3A%20RuntimeError" in r.headers["location"]


async def test_panel_requires_login(env: TestEnv) -> None:
    esc_id = await _submit(env)
    transport = httpx.ASGITransport(app=create_app(env.container))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as anon:
        assert (await anon.get("/panel/")).status_code == 401
        assert (await anon.get(f"/panel/escalations/{esc_id}")).status_code == 401
        r = await anon.post(f"/panel/escalations/{esc_id}/approve", data=form(env))
        assert r.status_code == 401
    got = await env.store.get(esc_id)
    assert got is not None and got.status is EscalationStatus.PENDING


async def test_panel_post_needs_csrf_and_same_origin(
    client: httpx.AsyncClient, env: TestEnv
) -> None:
    call = ToolCall(name="delete_application", args={"application_id": "APP-000005"})
    esc_id = await _submit(env, pending=[call])
    url = f"/panel/escalations/{esc_id}/approve"
    assert (await client.post(url)).status_code == 403  # no token
    assert (await client.post(url, data={"csrf": "x" * 64})).status_code == 403
    # op2's token is not valid for op1
    assert (await client.post(url, data=form(env, "op2"))).status_code == 403
    evil = {"Origin": "http://evil.example"}
    assert (await client.post(url, data=form(env), headers=evil)).status_code == 403
    assert env.crm.calls == []
    page = await client.get(f"/panel/escalations/{esc_id}")
    assert env.container.security.csrf_token("op1") in page.text
    ok = await client.post(url, data=form(env), headers={"Origin": "http://test"})
    assert ok.status_code == 303 and env.crm.calls[0].name == "delete_application"


async def test_reject_via_form_runs_nothing(client: httpx.AsyncClient, env: TestEnv) -> None:
    call = ToolCall(name="delete_application", args={"application_id": "APP-000001"})
    esc_id = await _submit(env, pending=[call])
    page = await client.get(f"/panel/escalations/{esc_id}")
    assert "/reject" in page.text
    r = await client.post(f"/panel/escalations/{esc_id}/reject", data=form(env, text="ignored"))
    assert r.status_code == 303 and "ok=reject" in r.headers["location"]
    got = await env.store.get(esc_id)
    assert got is not None and got.status is EscalationStatus.REJECTED
    assert env.crm.calls == []
