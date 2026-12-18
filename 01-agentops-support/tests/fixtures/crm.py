"""Shared fixtures owned by the crm build agent (see docs/CONTRACT.md).

``crm_repo``   CRMRepository on a per-test SQLite file seeded from ``mini_crm_seed``
``approval_signer`` HMAC signer the ``crm_server`` trusts for dangerous tools
``crm_server`` FastMCP ``crm-mcp`` over ``crm_repo``
``crm_client`` in-memory MCP ``CRMToolClient`` connected to ``crm_server``
"""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest
from mcp.server.fastmcp import FastMCP
from sqlalchemy.ext.asyncio import AsyncEngine

from agentops.core.approval import ApprovalSigner
from agentops.core.datasets import CRMSeed
from agentops.core.protocols import CRMToolClient
from agentops.crm import CRMRepository, create_engine, create_session_factory, init_db, load_seed
from agentops.mcp_client import open_crm_client
from agentops.mcp_server import build_server


@pytest.fixture
async def crm_engine(tmp_sqlite_url: str) -> AsyncIterator[AsyncEngine]:
    engine = create_engine(tmp_sqlite_url)
    await init_db(engine)
    yield engine
    await engine.dispose()


@pytest.fixture
async def crm_repo(crm_engine: AsyncEngine, mini_crm_seed: CRMSeed) -> CRMRepository:
    factory = create_session_factory(crm_engine)
    await load_seed(factory, mini_crm_seed)
    return CRMRepository(factory)


@pytest.fixture
def approval_signer() -> ApprovalSigner:
    return ApprovalSigner("test-approval-secret")


@pytest.fixture
def crm_server(crm_repo: CRMRepository, approval_signer: ApprovalSigner) -> FastMCP:
    return build_server(crm_repo, approvals=approval_signer)


@pytest.fixture
async def crm_client(crm_server: FastMCP) -> AsyncIterator[CRMToolClient]:
    async with open_crm_client(server=crm_server) as client:
        yield client
