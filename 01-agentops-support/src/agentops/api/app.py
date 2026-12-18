"""FastAPI app factory: chat API, escalation API, operator panel, web widget."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from typing import Annotated, Any

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from agentops.api.container import AppContainer
from agentops.api.schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    OperatorActionResponse,
    OperatorRejectRequest,
    OperatorTextRequest,
)
from agentops.api.security import CHAT_TOKEN_HEADER, ChatSession, operator_from_request
from agentops.channels.web import WEB_STATIC_DIR, build_web_router
from agentops.core.logging import get_logger
from agentops.core.types import Channel, Escalation, EscalationStatus, IncomingMessage
from agentops.panel.actions import OperatorOutcome
from agentops.panel.routes import STATIC_DIR as PANEL_STATIC_DIR
from agentops.panel.routes import build_router as build_panel_router
from agentops.panel.schemas import OperatorMessage, TrainingExample
from agentops.panel.store import EscalationNotFoundError, EscalationStateError

log = get_logger(__name__)


def _app_version() -> str:
    try:
        return version("agentops-support")
    except PackageNotFoundError:  # pragma: no cover - running from a source checkout
        return "0.0.0"


class ContainerRef:
    """Late-bound container: routers are built before the lifespan creates it."""

    def __init__(self, container: AppContainer | None = None) -> None:
        self._container = container

    def set(self, container: AppContainer | None) -> None:
        self._container = container

    def get(self) -> AppContainer:
        if self._container is None:
            raise RuntimeError("AppContainer is not initialised (lifespan not started)")
        return self._container

    def __getattr__(self, name: str) -> Any:
        return getattr(self.get(), name)


def get_container(request: Request) -> AppContainer:
    ref: ContainerRef = request.app.state.container_ref
    return ref.get()


ContainerDep = Annotated[AppContainer, Depends(get_container)]


def require_operator(request: Request, container: ContainerDep) -> str:
    return operator_from_request(request, container.security)


OperatorDep = Annotated[str, Depends(require_operator)]


def chat_session(
    container: ContainerDep,
    token: Annotated[str | None, Header(alias=CHAT_TOKEN_HEADER)] = None,
) -> ChatSession:
    session = container.security.verify_chat(token)
    if session is None:
        raise HTTPException(401, "invalid conversation token")
    return session


ChatSessionDep = Annotated[ChatSession, Depends(chat_session)]


def _outcome(outcome: OperatorOutcome) -> OperatorActionResponse:
    return OperatorActionResponse(
        escalation=outcome.escalation,
        sent_text=outcome.sent_text,
        tool_results=outcome.tool_results,
        training_example=outcome.example,
    )


def _build_api_router() -> APIRouter:
    router = APIRouter(prefix="/api", tags=["api"])

    @router.post("/chat", response_model=ChatResponse)
    async def chat(body: ChatRequest, container: ContainerDep) -> ChatResponse:
        security = container.security
        if body.conversation_token is not None:
            session = security.verify_chat(body.conversation_token)
            if session is None:
                raise HTTPException(401, "invalid conversation token")
            if body.participant_id is not None and body.participant_id != session.participant_id:
                raise HTTPException(403, "start a new conversation to switch participant")
            token = body.conversation_token
        else:
            if body.participant_id is not None and not security.demo_login:
                raise HTTPException(403, "participant login is not enabled for the web chat")
            session, token = security.new_chat(body.participant_id)
        turn = await container.service.handle(
            IncomingMessage(
                conversation_id=session.conversation_id,
                text=body.text,
                channel=Channel.WEB,
                participant_id=session.participant_id,
                language_hint=body.language,
            )
        )
        return ChatResponse(**turn.model_dump(), conversation_token=token)

    @router.get("/conversations/{conversation_id}/messages", response_model=list[OperatorMessage])
    async def operator_messages(
        conversation_id: str,
        container: ContainerDep,
        session: ChatSessionDep,
        after: Annotated[datetime | None, Query()] = None,
    ) -> list[OperatorMessage]:
        """Operator replies for the web widget's poll loop (own conversation only)."""
        if session.conversation_id != conversation_id:
            raise HTTPException(403, "not your conversation")
        return await container.escalations.list_operator_messages(conversation_id, after=after)

    @router.get("/escalations", response_model=list[Escalation])
    async def list_escalations(
        container: ContainerDep,
        _operator: OperatorDep,
        status: EscalationStatus | None = EscalationStatus.PENDING,
    ) -> list[Escalation]:
        return await container.escalations.list(status)

    @router.get("/escalations/{escalation_id}", response_model=Escalation)
    async def get_escalation(
        escalation_id: str, container: ContainerDep, _operator: OperatorDep
    ) -> Escalation:
        esc = await container.escalations.get(escalation_id)
        if esc is None:
            raise HTTPException(404, "escalation not found")
        return esc

    async def run_action(
        container: AppContainer, action: str, escalation_id: str, *args: str
    ) -> OperatorActionResponse:
        try:
            outcome: OperatorOutcome = await getattr(container.actions, action)(
                escalation_id, *args
            )
        except EscalationNotFoundError as exc:
            raise HTTPException(404, "escalation not found") from exc
        except EscalationStateError as exc:
            raise HTTPException(409, str(exc)) from exc
        return _outcome(outcome)

    @router.post("/escalations/{escalation_id}/approve", response_model=OperatorActionResponse)
    async def approve(
        escalation_id: str, container: ContainerDep, operator: OperatorDep
    ) -> OperatorActionResponse:
        return await run_action(container, "approve", escalation_id, operator)

    @router.post("/escalations/{escalation_id}/edit", response_model=OperatorActionResponse)
    async def edit(
        escalation_id: str,
        body: OperatorTextRequest,
        container: ContainerDep,
        operator: OperatorDep,
    ) -> OperatorActionResponse:
        return await run_action(container, "edit", escalation_id, operator, body.text)

    @router.post("/escalations/{escalation_id}/reject", response_model=OperatorActionResponse)
    async def reject(
        escalation_id: str,
        container: ContainerDep,
        operator: OperatorDep,
        body: OperatorRejectRequest | None = None,
    ) -> OperatorActionResponse:
        text = body.text if body is not None else ""
        return await run_action(container, "reject", escalation_id, operator, text)

    @router.post("/escalations/{escalation_id}/take_over", response_model=OperatorActionResponse)
    async def take_over(
        escalation_id: str, container: ContainerDep, operator: OperatorDep
    ) -> OperatorActionResponse:
        return await run_action(container, "take_over", escalation_id, operator)

    @router.post("/escalations/{escalation_id}/reply", response_model=OperatorActionResponse)
    async def reply(
        escalation_id: str,
        body: OperatorTextRequest,
        container: ContainerDep,
        operator: OperatorDep,
    ) -> OperatorActionResponse:
        return await run_action(container, "reply", escalation_id, operator, body.text)

    @router.post("/escalations/{escalation_id}/close", response_model=OperatorActionResponse)
    async def close(
        escalation_id: str, container: ContainerDep, operator: OperatorDep
    ) -> OperatorActionResponse:
        return await run_action(container, "close", escalation_id, operator)

    @router.get("/training-examples", response_model=list[TrainingExample])
    async def training_examples(
        container: ContainerDep, _operator: OperatorDep
    ) -> list[TrainingExample]:
        return await container.escalations.list_training_examples()

    return router


def create_app(container: AppContainer | None = None) -> FastAPI:
    """App factory. Without ``container`` the lifespan builds (and closes) the real one."""
    ref = ContainerRef(container)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        owned: AppContainer | None = None
        if container is None:
            owned = await AppContainer.create()
            ref.set(owned)
        try:
            yield
        finally:
            if owned is not None:
                await owned.aclose()
                ref.set(None)

    app = FastAPI(
        title="AgentOps Support API",
        version=_app_version(),
        description="Multi-agent support (LangGraph + MCP + HITL) for kk/ru/en users.",
        lifespan=lifespan,
    )
    app.state.container_ref = ref

    @app.get("/health", response_model=HealthResponse, tags=["ops"])
    async def health() -> HealthResponse:
        c = ref.get()
        return HealthResponse(
            status="ok",
            version=_app_version(),
            llm_provider=c.settings.llm_provider,
            llm_model=c.llm.model,
            env=c.settings.app_env,
        )

    @app.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse("/widget")

    app.include_router(_build_api_router())
    app.include_router(build_web_router())
    app.include_router(build_panel_router(ref), prefix="/panel")
    app.mount("/static", StaticFiles(directory=WEB_STATIC_DIR), name="static")
    app.mount("/panel/static", StaticFiles(directory=PANEL_STATIC_DIR), name="panel-static")
    return app
