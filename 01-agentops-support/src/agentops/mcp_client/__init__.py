"""MCP client facade implementing ``core.protocols.CRMToolClient``."""

from agentops.mcp_client.client import (
    DEFAULT_TIMEOUT_S,
    MCPCRMClient,
    open_crm_client,
    open_memory_session,
)

__all__ = ["DEFAULT_TIMEOUT_S", "MCPCRMClient", "open_crm_client", "open_memory_session"]
