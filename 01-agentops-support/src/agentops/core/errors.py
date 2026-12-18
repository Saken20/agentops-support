"""Exception hierarchy shared across modules."""

from __future__ import annotations


class AgentOpsError(Exception):
    """Base class for all project errors."""


class LLMError(AgentOpsError):
    """Transport/API failure talking to the LLM endpoint."""


class LLMStructuredOutputError(LLMError):
    """Model output could not be parsed into the requested schema after repair retries."""

    def __init__(self, message: str, raw_output: str) -> None:
        super().__init__(message)
        self.raw_output = raw_output


class ToolError(AgentOpsError):
    """MCP tool call failed (transport or tool-level error)."""


class PolicyViolationError(AgentOpsError):
    """An action was attempted that the action policy forbids."""


class EmbeddingsUnavailableError(LLMError):
    """No embedding model configured; callers should fall back to hashed embeddings."""
