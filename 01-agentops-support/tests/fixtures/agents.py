"""Shared agents fixtures (see docs/CONTRACT.md section 4.E): offline LLM + in-process fakes."""

from __future__ import annotations

import pytest

from agentops.agents.deps import AgentDeps
from agentops.agents.offline import build_offline_llm
from agentops.agents.service import ConversationService
from agentops.agents.testing import build_test_deps
from agentops.core.config import Settings
from agentops.core.datasets import CRMSeed, KBArticle


@pytest.fixture
def agent_deps(sample_kb: list[KBArticle], mini_crm_seed: CRMSeed, settings: Settings) -> AgentDeps:
    return build_test_deps(
        build_offline_llm(), articles=sample_kb, seed=mini_crm_seed, settings=settings
    )


@pytest.fixture
def conversation_service(agent_deps: AgentDeps) -> ConversationService:
    return ConversationService(agent_deps)
