"""Application settings loaded from environment variables / `.env`.

Env var names are the upper-cased field names (e.g. ``LLM_BASE_URL``); no prefix.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data"

_LOCAL_HOSTS = {
    "localhost",
    "127.0.0.1",
    "::1",
    "0.0.0.0",
    "ollama",
    "vllm",
    "host.docker.internal",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- app ---
    app_env: Literal["dev", "test", "prod"] = "dev"
    log_level: str = "INFO"
    log_json: bool = True
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # --- LLM (any OpenAI-compatible endpoint: Ollama /v1, vLLM, hosted API) ---
    llm_provider: Literal["openai_compat", "fake"] = "openai_compat"
    llm_base_url: str = "http://localhost:11434/v1"
    llm_model: str = "qwen3:1.7b"
    llm_api_key: SecretStr = SecretStr("ollama")
    llm_timeout_s: float = 120.0
    llm_max_retries: int = 2
    llm_temperature: float = 0.0
    llm_max_tokens: int = 1024
    # qwen3 reasons in <think> blocks by default; "/no_think" makes it faster and cheaper.
    llm_disable_thinking: bool = True
    # None = auto: mask PII only when the endpoint is not a local/self-hosted host.
    llm_mask_pii: bool | None = None
    llm_cost_per_1k_prompt_usd: float = 0.0
    llm_cost_per_1k_completion_usd: float = 0.0
    llm_judge_model: str | None = None

    # --- embeddings (empty EMBED_MODEL => offline hashed n-gram embedder) ---
    embed_base_url: str | None = None
    embed_model: str | None = None
    embed_api_key: SecretStr | None = None
    embed_dim: int = 384

    # --- storage ---
    database_url: str = "sqlite+aiosqlite:///./agentops.db"
    redis_url: str | None = "redis://localhost:6379/0"
    use_fake_redis: bool = False

    # --- MCP ---
    crm_mcp_url: str = "http://localhost:8001/mcp"
    crm_mcp_transport: Literal["http", "memory"] = "http"
    # loopback by default; a non-loopback bind requires MCP_AUTH_TOKEN
    mcp_host: str = "127.0.0.1"
    mcp_port: int = 8001
    # bearer token the api sends to crm-mcp over streamable HTTP
    mcp_auth_token: SecretStr | None = None

    # --- security ---
    # HMAC key for operator approvals of dangerous tools (api + crm-mcp must share it);
    # unset = random per process, so approvals then only work with the in-memory transport
    approval_secret: SecretStr | None = None
    # HMAC key for web chat session tokens and panel CSRF tokens; unset = random per process
    session_secret: SecretStr | None = None
    # operator logins for /panel and /api/escalations: "alice:<password>,bob:<password>"
    operator_accounts: SecretStr | None = None
    # demo only: the widget may pick which synthetic participant is "logged in"
    web_demo_login: bool = False

    # --- RAG ---
    kb_dir: Path = DATA_DIR / "kb"
    rag_top_k: int = 4
    rag_rrf_k: int = 60
    # below this top RetrievedChunk.relevance the faq agent escalates with NO_ANSWER
    rag_min_relevance: float = 0.2
    # on-disk cache for model embeddings of the KB (unused by the offline embedder)
    rag_cache_dir: Path | None = None

    # --- agent behaviour ---
    escalation_confidence_threshold: float = 0.6
    # rule-based language detection below this confidence defers to the router LLM
    language_llm_threshold: float = 0.6
    memory_window: int = 10
    memory_summary_threshold: int = 20
    # off by default: a 1-2B local model is a weak classifier (see README); with it on, only
    # texts the heuristics score >= injection_llm_min_score cost an LLM call
    injection_llm_classifier: bool = False
    injection_llm_min_score: float = 0.2
    dangerous_tools: list[str] = Field(
        default_factory=lambda: ["create_payment", "delete_application"]
    )
    training_examples_path: Path = DATA_DIR / "training_examples.jsonl"

    # --- observability ---
    otel_enabled: bool = False
    otel_exporter_otlp_endpoint: str = "http://localhost:4317"
    otel_service_name: str = "agentops-support"

    # --- channels ---
    telegram_bot_token: SecretStr | None = None
    public_base_url: str = "http://localhost:8000"

    @field_validator(
        "embed_base_url",
        "embed_model",
        "embed_api_key",
        "redis_url",
        "llm_mask_pii",
        "llm_judge_model",
        "telegram_bot_token",
        "rag_cache_dir",
        "mcp_auth_token",
        "approval_secret",
        "session_secret",
        "operator_accounts",
        mode="before",
    )
    @classmethod
    def _blank_to_none(cls, value: Any) -> Any:
        # `KEY=` (or an uninitialised placeholder) in .env / compose means "unset"
        if isinstance(value, str) and value.strip() in {"", "__GENERATE__"}:
            return None
        return value

    @property
    def effective_embed_base_url(self) -> str:
        return self.embed_base_url or self.llm_base_url

    def secret(self, name: Literal["approval_secret", "session_secret"]) -> str:
        """Configured secret, else a random per-process one (dev/test only)."""
        value: SecretStr | None = getattr(self, name)
        if value is not None:
            return value.get_secret_value()
        if self.app_env == "prod":
            # api and crm-mcp must share these keys; per-process randoms would never verify
            raise RuntimeError(f"{name.upper()} must be set in prod")
        from agentops.core.approval import process_secret

        return process_secret(name)

    @property
    def mcp_host_is_loopback(self) -> bool:
        return self.mcp_host in {"127.0.0.1", "localhost", "::1"}

    @property
    def llm_is_local(self) -> bool:
        host = urlparse(self.llm_base_url).hostname or ""
        return host in _LOCAL_HOSTS or host.endswith(".local")

    @property
    def should_mask_llm_input(self) -> bool:
        if self.llm_mask_pii is not None:
            return self.llm_mask_pii
        return not self.llm_is_local


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def reset_settings_cache() -> None:
    """Drop the cached Settings so the next get_settings() re-reads env (tests)."""
    get_settings.cache_clear()
