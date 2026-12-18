"""``python -m agentops.mcp_server`` / ``crm-mcp``: serve the CRM over streamable HTTP at /mcp."""

from __future__ import annotations

import asyncio

from agentops.core.config import Settings, get_settings
from agentops.core.logging import configure_logging, get_logger
from agentops.mcp_server.server import build_http_app, crm_server_from_settings

log = get_logger(__name__)


def _setup_observability(settings: Settings) -> None:
    try:
        from agentops.observability import setup_observability
    except ImportError:  # observability is optional for the standalone server
        configure_logging(settings.log_level, json=settings.log_json)
        return
    setup_observability(settings)


async def serve(settings: Settings) -> None:
    import uvicorn

    async with crm_server_from_settings(settings) as server:
        app = build_http_app(server, settings)
        log.info(
            "crm_mcp_started",
            host=settings.mcp_host,
            port=settings.mcp_port,
            path=server.settings.streamable_http_path,
            auth=settings.mcp_auth_token is not None,
        )
        config = uvicorn.Config(
            app, host=settings.mcp_host, port=settings.mcp_port, log_config=None
        )
        await uvicorn.Server(config).serve()


def main() -> None:
    settings = get_settings()
    _setup_observability(settings)
    asyncio.run(serve(settings))


if __name__ == "__main__":
    main()
