"""Shared API / panel fixtures (see docs/CONTRACT.md section 4.F)."""

from __future__ import annotations

from collections.abc import AsyncIterator

import httpx
import pytest

from agentops.api.app import create_app
from agentops.api.container import open_panel_store
from agentops.core.config import Settings
from agentops.panel.store import EscalationStore
from tests.api.fakes import build_test_env


@pytest.fixture
async def escalation_store(settings: Settings) -> AsyncIterator[EscalationStore]:
    engine, store = await open_panel_store(settings.database_url, settings.training_examples_path)
    yield store
    await engine.dispose()


@pytest.fixture
async def app_client(settings: Settings) -> AsyncIterator[httpx.AsyncClient]:
    """httpx client over ASGI; the container is wired from fakes (tests/api/fakes.py)."""
    env = await build_test_env(settings)
    transport = httpx.ASGITransport(app=create_app(env.container))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client
    await env.container.aclose()
