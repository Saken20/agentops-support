"""``python -m agentops.api`` / ``agentops-api``: serve the API with uvicorn."""

from __future__ import annotations

import uvicorn

from agentops.core.config import get_settings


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
