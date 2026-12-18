"""Composition root: the one place where the production object graph is wired.

Settings -> LLM client -> hybrid retriever over ``KB_DIR`` -> MCP CRM client -> guardrails
-> memory (+ summarizer) -> LangGraph agents -> ConversationService -> FastAPI app.

``uvicorn agentops.app:app`` serves it; the container is built in the app lifespan, so
importing this module is cheap and side-effect free.
"""

from __future__ import annotations

from contextlib import AsyncExitStack

import uvicorn
from fastapi import FastAPI

from agentops.agents.deps import AgentDeps
from agentops.agents.graph import build_graph
from agentops.agents.service import ConversationService
from agentops.api.app import create_app
from agentops.api.container import AppContainer, open_panel_store
from agentops.channels.outbound import ChannelMessenger, TelegramSender
from agentops.core.approval import ApprovalSigner
from agentops.core.config import Settings, get_settings
from agentops.core.logging import get_logger
from agentops.core.protocols import CRMToolClient, LLMClient
from agentops.guardrails import RegexPIIMasker, build_injection_detector
from agentops.guardrails.policy import DefaultActionPolicy
from agentops.llm import build_llm
from agentops.mcp_client import open_crm_client
from agentops.memory import ConversationSummarizer, build_memory_store
from agentops.observability import setup_observability
from agentops.rag import load_retriever

log = get_logger(__name__)


async def build_container(
    settings: Settings | None = None,
    *,
    llm: LLMClient | None = None,
    crm: CRMToolClient | None = None,
    telegram_bot: TelegramSender | None = None,
) -> AppContainer:
    """Build every long-lived dependency; the returned container owns and closes them.

    ``llm`` / ``crm`` overrides exist for evals and tests (offline LLM, pre-built MCP client).
    """
    s = settings or get_settings()
    setup_observability(s)
    stack = AsyncExitStack()
    try:
        masker = RegexPIIMasker()
        llm = llm or build_llm(s, masker=masker)
        retriever = await load_retriever(s, llm, cache_dir=s.rag_cache_dir)
        if crm is None:
            # streamable HTTP to crm-mcp, or an in-process server when CRM_MCP_TRANSPORT=memory
            crm = await stack.enter_async_context(open_crm_client(s))
        memory = build_memory_store(s)
        aclose = getattr(memory, "aclose", None)
        if aclose is not None:
            stack.push_async_callback(aclose)  # redis pool would otherwise leak sockets
        summarizer = ConversationSummarizer(llm, memory, s)

        engine, store = await open_panel_store(
            s.database_url, s.training_examples_path, masker=masker
        )
        stack.push_async_callback(engine.dispose)

        bot = telegram_bot
        if bot is None and s.telegram_bot_token is not None:
            # send-only bot so operator replies reach Telegram from the API process
            from aiogram import Bot

            aiogram_bot = Bot(token=s.telegram_bot_token.get_secret_value())
            stack.push_async_callback(aiogram_bot.session.close)
            bot = aiogram_bot
        messenger = ChannelMessenger(store, bot=bot)

        deps = AgentDeps(
            settings=s,
            llm=llm,
            retriever=retriever,
            crm=crm,
            memory=memory,
            masker=masker,
            injection_detector=build_injection_detector(s, llm=llm),
            # same key as crm-mcp: an approval is only valid if the panel signed it
            policy=DefaultActionPolicy(
                s.dangerous_tools, signer=ApprovalSigner(s.secret("approval_secret"))
            ),
            escalation_sink=store,
            summarizer=summarizer,
        )
        graph = build_graph(deps)
        service = ConversationService(deps, graph=graph)
    except BaseException:
        await stack.aclose()
        raise

    log.info(
        "container_ready",
        llm_model=llm.model,
        llm_provider=s.llm_provider,
        kb_articles=len(retriever),
        crm_transport=s.crm_mcp_transport,
    )
    return AppContainer(
        settings=s,
        llm=llm,
        retriever=retriever,
        memory=memory,
        crm=crm,
        masker=masker,
        escalations=store,
        service=service,
        messenger=messenger,
        deps=deps,
        graph=graph,
        summarizer=summarizer,
        engine=engine,
        exit_stack=stack,
    )


def create_application(container: AppContainer | None = None) -> FastAPI:
    """FastAPI app; without ``container`` the lifespan builds one via :func:`build_container`."""
    return create_app(container)


app = create_application()


def main() -> None:  # pragma: no cover - thin process entrypoint
    s = get_settings()
    uvicorn.run(
        "agentops.app:app",
        host=s.api_host,
        port=s.api_port,
        log_config=None,  # structlog's handler (setup_observability) formats uvicorn logs too
        proxy_headers=True,
    )


if __name__ == "__main__":  # pragma: no cover
    main()
