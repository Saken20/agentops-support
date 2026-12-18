"""Dependency container shared by the API, the Telegram bot, the demo and the evals.

``AppContainer.create`` delegates to the composition root ``agentops.app.build_container``;
tests construct ``AppContainer`` directly from fakes.
"""

from __future__ import annotations

from contextlib import AsyncExitStack
from pathlib import Path
from types import TracebackType
from typing import Any

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from agentops.agents.deps import AgentDeps
from agentops.agents.service import ConversationService, GraphRunner
from agentops.api.security import Security
from agentops.channels.outbound import ChannelMessenger, TelegramSender
from agentops.core.config import Settings
from agentops.core.protocols import (
    CRMToolClient,
    LLMClient,
    MemoryStore,
    PIIMasker,
    Retriever,
    Summarizer,
)
from agentops.panel.actions import OperatorService, load_result_renderer
from agentops.panel.store import EscalationStore, init_panel_db


def create_db_engine(database_url: str) -> AsyncEngine:
    kwargs: dict[str, Any] = {}
    if database_url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    return create_async_engine(database_url, **kwargs)


async def open_panel_store(
    database_url: str, training_path: Path, *, masker: PIIMasker | None = None
) -> tuple[AsyncEngine, EscalationStore]:
    """Engine + initialised panel tables + store (caller disposes the engine)."""
    engine = create_db_engine(database_url)
    await init_panel_db(engine)
    factory: async_sessionmaker[AsyncSession] = async_sessionmaker(engine, expire_on_commit=False)
    return engine, EscalationStore(factory, training_path=training_path, masker=masker)


class AppContainer:
    """Owns every long-lived dependency; ``aclose()`` (or ``async with``) releases them."""

    def __init__(
        self,
        *,
        settings: Settings,
        llm: LLMClient,
        retriever: Retriever | None,
        memory: MemoryStore,
        crm: CRMToolClient | None,
        masker: PIIMasker,
        escalations: EscalationStore,
        service: ConversationService,
        messenger: ChannelMessenger,
        actions: OperatorService | None = None,
        deps: AgentDeps | None = None,
        graph: GraphRunner | None = None,
        summarizer: Summarizer | None = None,
        engine: AsyncEngine | None = None,
        exit_stack: AsyncExitStack | None = None,
    ) -> None:
        self.settings = settings
        self.llm = llm
        self.retriever = retriever
        self.memory = memory
        self.crm = crm
        self.masker = masker
        self.escalations = escalations
        self.service = service
        self.messenger = messenger
        policy = deps.policy if deps is not None else None
        self.actions = actions or OperatorService(
            store=escalations,
            memory=memory,
            messenger=messenger,
            crm=crm,
            masker=masker,
            renderer=load_result_renderer(),
            signer=getattr(policy, "signer", None),
            policy=policy,
        )
        self._security: Security | None = None
        self.deps = deps
        self.graph = graph
        self.summarizer = summarizer
        self.engine = engine
        self._stack = exit_stack or AsyncExitStack()
        self._closed = False

    @property
    def security(self) -> Security:
        """Operator logins and HMAC keys; built on first HTTP use (demo/evals never need it)."""
        if self._security is None:
            self._security = Security(self.settings)
        return self._security

    @classmethod
    async def create(
        cls,
        settings: Settings | None = None,
        *,
        llm: LLMClient | None = None,
        crm: CRMToolClient | None = None,
        telegram_bot: TelegramSender | None = None,
    ) -> AppContainer:
        """Production wiring; the composition root lives in :mod:`agentops.app`."""
        from agentops.app import build_container

        return await build_container(settings, llm=llm, crm=crm, telegram_bot=telegram_bot)

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        await self._stack.aclose()

    async def __aenter__(self) -> AppContainer:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()
