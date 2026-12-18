"""``python -m agentops.mcp_server`` entry point (without binding a real port)."""

from __future__ import annotations

import builtins
from pathlib import Path
from typing import Any

import pytest
import uvicorn
from pydantic import SecretStr

import agentops.mcp_server.__main__ as main_mod
import agentops.mcp_server.server as server_mod
from agentops.core.config import Settings


async def test_serve_builds_server_on_settings(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(server_mod, "DEFAULT_SEED_PATH", tmp_path / "none.json")
    served: list[uvicorn.Config] = []

    async def fake_serve(self: uvicorn.Server, sockets: Any = None) -> None:
        served.append(self.config)

    monkeypatch.setattr(uvicorn.Server, "serve", fake_serve)
    cfg = settings.model_copy(update={"mcp_port": 9555, "mcp_auth_token": SecretStr("t0k")})
    await main_mod.serve(cfg)
    assert len(served) == 1
    assert served[0].port == 9555 and served[0].host == "127.0.0.1"
    assert isinstance(served[0].app, server_mod.BearerAuthMiddleware)


async def test_serve_refuses_public_bind_without_token(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(server_mod, "DEFAULT_SEED_PATH", tmp_path / "none.json")
    with pytest.raises(RuntimeError, match="MCP_AUTH_TOKEN"):
        await main_mod.serve(settings.model_copy(update={"mcp_host": "0.0.0.0"}))


def test_main_wires_settings_and_observability(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    async def fake_serve(_settings: Settings) -> None:
        calls.append("serve")

    monkeypatch.setattr(main_mod, "serve", fake_serve)
    monkeypatch.setattr(main_mod, "_setup_observability", lambda _s: calls.append("obs"))
    main_mod.main()
    assert calls == ["obs", "serve"]


def test_setup_observability_falls_back_to_logging(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_import = builtins.__import__
    configured: list[Any] = []

    def no_observability(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "agentops.observability":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_observability)
    monkeypatch.setattr(main_mod, "configure_logging", lambda *a, **k: configured.append((a, k)))
    main_mod._setup_observability(settings)
    assert configured and configured[0][1] == {"json": settings.log_json}
