from __future__ import annotations

import importlib.util
import re
from pathlib import Path
from types import ModuleType

import pytest

from agentops.api.security import Security, parse_accounts
from agentops.core.config import Settings

ROOT = Path(__file__).resolve().parents[2]


def _load_init_env() -> ModuleType:
    spec = importlib.util.spec_from_file_location("init_env", ROOT / "scripts" / "init_env.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_parse_accounts_rejects_malformed_and_placeholder() -> None:
    assert parse_accounts(" a:1 , b:2 ,") == {"a": "1", "b": "2"}
    for bad in ("nopassword", "a:", "bad name:pw", "operator:__GENERATE__"):
        with pytest.raises(ValueError):
            parse_accounts(bad)


def test_prod_requires_operator_accounts_and_shared_secrets(settings: Settings) -> None:
    prod = settings.model_copy(
        update={"app_env": "prod", "operator_accounts": None, "session_secret": None}
    )
    with pytest.raises(RuntimeError, match="OPERATOR_ACCOUNTS"):
        Security(prod)
    for name in ("approval_secret", "session_secret"):
        with pytest.raises(RuntimeError, match=name.upper()):
            prod.model_copy(update={name: None}).secret(name)  # type: ignore[arg-type]


def test_dev_without_accounts_gets_random_operator_password(settings: Settings) -> None:
    dev = settings.model_copy(update={"app_env": "dev", "operator_accounts": None})
    first, second = Security(dev), Security(dev)
    assert first._accounts.keys() == {"operator"}
    assert first._accounts != second._accounts


def test_placeholder_env_value_counts_as_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MCP_AUTH_TOKEN", "__GENERATE__")
    assert Settings().mcp_auth_token is None


def test_init_env_fills_every_placeholder_with_distinct_secrets(tmp_path: Path) -> None:
    init_env = _load_init_env()
    out = tmp_path / ".env"
    assert init_env.main(["--out", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert "__GENERATE__" not in text
    secrets = re.findall(r"^(?:\w*(?:SECRET|PASSWORD|TOKEN))=(\S+)", text, re.MULTILINE)
    assert len(secrets) >= 5 and len(set(secrets)) == len(secrets)
    parse_accounts(re.search(r"^OPERATOR_ACCOUNTS=(\S+)", text, re.MULTILINE).group(1))  # type: ignore[union-attr]
    before = text
    assert init_env.main(["--out", str(out)]) == 0  # never overwrites silently
    assert out.read_text(encoding="utf-8") == before
