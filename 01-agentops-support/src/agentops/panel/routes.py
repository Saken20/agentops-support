"""Operator panel: Jinja2 pages enhanced with HTMX (works without JS too).

Plain HTML forms POST and get a 303 redirect back; ``hx-boost`` turns them into AJAX
swaps and the queue polls a partial every few seconds. Every route needs an operator login
(HTTP Basic, ``api.security``); every POST is same-origin only and carries a CSRF token.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Protocol
from urllib.parse import quote

from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates

from agentops.api.security import Security, operator_from_request
from agentops.core.logging import get_logger
from agentops.core.protocols import MemoryStore
from agentops.core.types import EscalationStatus, Language
from agentops.panel.actions import OperatorService
from agentops.panel.i18n import UI_LANG_COOKIE, labels, parse_ui_lang
from agentops.panel.store import EscalationNotFoundError, EscalationStateError, EscalationStore

log = get_logger(__name__)

PANEL_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = PANEL_DIR / "templates"
STATIC_DIR = PANEL_DIR / "static"

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

_STATUS_FILTERS: dict[str, list[EscalationStatus] | None] = {
    "pending": [EscalationStatus.PENDING],
    "taken_over": [EscalationStatus.TAKEN_OVER],
    "open": [EscalationStatus.PENDING, EscalationStatus.TAKEN_OVER],
    "all": None,
}
_DIALOG_LIMIT = 50
Csrf = Annotated[str | None, Form()]


class PanelContext(Protocol):
    """What the panel needs from the app container."""

    escalations: EscalationStore
    memory: MemoryStore
    actions: OperatorService
    security: Security


def _ui_lang(request: Request) -> Language:
    return parse_ui_lang(request.query_params.get("ui") or request.cookies.get(UI_LANG_COOKIE))


def _remember_prefs(request: Request, response: Response, lang: Language) -> None:
    secure = request.url.scheme == "https"
    response.set_cookie(UI_LANG_COOKIE, lang.value, samesite="strict", httponly=True, secure=secure)


def build_router(container: PanelContext) -> APIRouter:
    """``container`` is read lazily, so a proxy filled in by the app lifespan works too."""

    def current_operator(request: Request) -> str:
        return operator_from_request(request, container.security)

    router = APIRouter(tags=["panel"], dependencies=[Depends(current_operator)])
    # a default, not an Annotated alias: FastAPI cannot resolve closure names in annotations
    operator_dep = Depends(current_operator)

    def render(request: Request, name: str, **ctx: object) -> HTMLResponse:
        lang = _ui_lang(request)
        operator = current_operator(request)
        response = templates.TemplateResponse(
            request,
            name,
            {
                "t": labels(lang),
                "ui_lang": lang.value,
                "languages": [code.value for code in Language],
                "operator": operator,
                "csrf": container.security.csrf_token(operator),
                **ctx,
            },
        )
        _remember_prefs(request, response, lang)
        return response

    async def queue_items(status: str) -> list[object]:
        statuses = _STATUS_FILTERS.get(status, _STATUS_FILTERS["open"])
        if statuses is None:
            return list(await container.escalations.list(None))
        return list(await container.escalations.list_statuses(statuses))

    @router.get("/", response_class=HTMLResponse, name="panel_queue")
    async def queue(request: Request, status: str = "open") -> HTMLResponse:
        return render(
            request,
            "queue.html",
            items=await queue_items(status),
            status=status,
            statuses=list(_STATUS_FILTERS),
            counts=await container.escalations.counts(),
        )

    @router.get("/partials/queue", response_class=HTMLResponse)
    async def queue_partial(request: Request, status: str = "open") -> HTMLResponse:
        return render(request, "_queue_rows.html", items=await queue_items(status))

    @router.get("/escalations/{escalation_id}", response_class=HTMLResponse)
    async def detail(
        request: Request, escalation_id: str, ok: str | None = None, error: str | None = None
    ) -> HTMLResponse:
        esc = await container.escalations.get(escalation_id)
        if esc is None:
            return render(request, "not_found.html", escalation_id=escalation_id)
        dialog = await container.memory.get_window(esc.conversation_id, _DIALOG_LIMIT)
        summary = await container.memory.get_summary(esc.conversation_id)
        return render(
            request,
            "detail.html",
            esc=esc,
            dialog=dialog,
            memory_summary=summary,
            handled_by=await container.escalations.get_operator(escalation_id),
            ok=ok,
            error=error,
        )

    @router.get("/partials/escalations/{escalation_id}/dialog", response_class=HTMLResponse)
    async def dialog_partial(request: Request, escalation_id: str) -> HTMLResponse:
        esc = await container.escalations.get(escalation_id)
        dialog = (
            await container.memory.get_window(esc.conversation_id, _DIALOG_LIMIT) if esc else []
        )
        return render(request, "_dialog.html", dialog=dialog)

    def back(escalation_id: str, *, ok: str | None = None, error: str | None = None) -> str:
        url = f"/panel/escalations/{quote(escalation_id)}"
        if error:
            return f"{url}?error={quote(error[:200])}"
        return f"{url}?ok={quote(ok)}" if ok else url

    async def act(
        request: Request,
        escalation_id: str,
        action: str,
        operator: str,
        csrf: str | None,
        **kwargs: str,
    ) -> Response:
        container.security.check_csrf(operator, csrf)
        try:
            method = getattr(container.actions, action)
            await method(escalation_id, operator, **kwargs)
            url = back(escalation_id, ok=action)
        except EscalationNotFoundError:
            url = back(escalation_id, error="not found")
        except EscalationStateError as exc:
            url = back(escalation_id, error=str(exc))
        except Exception as exc:
            # keep the operator on the page with a visible error instead of a bare 500
            log.exception("panel_action_failed", escalation_id=escalation_id, action=action)
            url = back(escalation_id, error=f"{action} failed: {type(exc).__name__}")
        response = RedirectResponse(url, status_code=303)
        _remember_prefs(request, response, _ui_lang(request))
        return response

    @router.post("/escalations/{escalation_id}/approve")
    async def approve(
        request: Request, escalation_id: str, operator: str = operator_dep, csrf: Csrf = None
    ) -> Response:
        return await act(request, escalation_id, "approve", operator, csrf)

    @router.post("/escalations/{escalation_id}/edit")
    async def edit(
        request: Request,
        escalation_id: str,
        text: Annotated[str, Form()],
        csrf: Csrf = None,
        operator: str = operator_dep,
    ) -> Response:
        return await act(request, escalation_id, "edit", operator, csrf, text=text)

    @router.post("/escalations/{escalation_id}/reject")
    async def reject(
        request: Request, escalation_id: str, operator: str = operator_dep, csrf: Csrf = None
    ) -> Response:
        # the draft textarea is shared with edit, so a decline sends the standard notice
        return await act(request, escalation_id, "reject", operator, csrf)

    @router.post("/escalations/{escalation_id}/take_over")
    async def take_over(
        request: Request, escalation_id: str, operator: str = operator_dep, csrf: Csrf = None
    ) -> Response:
        return await act(request, escalation_id, "take_over", operator, csrf)

    @router.post("/escalations/{escalation_id}/reply")
    async def reply(
        request: Request,
        escalation_id: str,
        text: Annotated[str, Form()],
        csrf: Csrf = None,
        operator: str = operator_dep,
    ) -> Response:
        return await act(request, escalation_id, "reply", operator, csrf, text=text)

    @router.post("/escalations/{escalation_id}/close")
    async def close(
        request: Request, escalation_id: str, operator: str = operator_dep, csrf: Csrf = None
    ) -> Response:
        return await act(request, escalation_id, "close", operator, csrf)

    @router.get("/training", response_class=HTMLResponse)
    async def training(request: Request) -> HTMLResponse:
        return render(
            request, "training.html", examples=await container.escalations.list_training_examples()
        )

    return router
