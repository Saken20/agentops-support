"""Full stack in-process: offline LLM, real SQLite CRM seeded from data/crm_seed.json, real
crm-mcp server over the in-memory MCP transport, fakeredis, real hybrid RAG over data/kb,
real guardrails, the LangGraph agents and the operator panel store.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest

from agentops.agents.offline import build_offline_llm
from agentops.api.container import AppContainer
from agentops.app import build_container
from agentops.core.config import DATA_DIR, Settings

pytestmark = pytest.mark.integration


@pytest.fixture
async def stack(settings: Settings) -> AsyncIterator[AppContainer]:
    if not (DATA_DIR / "crm_seed.json").exists() or not (DATA_DIR / "kb").is_dir():
        pytest.skip("generated data missing: run python data/generate.py")
    # conftest settings: CRM_MCP_TRANSPORT=memory, USE_FAKE_REDIS, per-test SQLite, OTel off
    container = await build_container(settings, llm=build_offline_llm())
    async with container:
        yield container
