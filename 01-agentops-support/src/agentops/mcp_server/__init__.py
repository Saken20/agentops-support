"""``crm-mcp``: MCP server over the mock CRM (FastMCP, streamable HTTP)."""

from agentops.mcp_server.server import (
    DANGEROUS_PREFIX,
    SERVER_NAME,
    build_http_app,
    build_server,
    build_server_from_settings,
    crm_server_from_settings,
)

__all__ = [
    "DANGEROUS_PREFIX",
    "SERVER_NAME",
    "build_http_app",
    "build_server",
    "build_server_from_settings",
    "crm_server_from_settings",
]
