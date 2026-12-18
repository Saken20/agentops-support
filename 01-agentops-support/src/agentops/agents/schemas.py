"""Structured-output schemas of the agent nodes.

Class names are unique project-wide: FakeLLM matches ``schema=`` by ``__name__``.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from agentops.core.tools import ToolName
from agentops.core.types import RouterDecision

__all__ = ["EscalationSummary", "FaqAnswer", "RouterDecision", "ToolSelection"]


def _clamp(value: Any) -> Any:
    # small models emit 1.2 or "0.8"; clamp instead of failing the whole turn
    try:
        return min(1.0, max(0.0, float(value)))
    except (TypeError, ValueError):
        return value


class ToolSelection(BaseModel):
    """One step of the ops agent: a tool call or a clarifying question."""

    model_config = ConfigDict(extra="ignore")

    tool: ToolName | None = None
    args: dict[str, Any] = Field(default_factory=dict)
    clarification: str | None = None
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)

    @field_validator("confidence", mode="before")
    @classmethod
    def _conf(cls, value: Any) -> Any:
        return _clamp(value)

    @field_validator("args", mode="before")
    @classmethod
    def _args(cls, value: Any) -> Any:
        return {} if value is None else value


class FaqAnswer(BaseModel):
    """Grounded FAQ answer with the KB article ids it relies on."""

    model_config = ConfigDict(extra="ignore")

    answer: str
    cited_article_ids: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)

    @field_validator("confidence", mode="before")
    @classmethod
    def _conf(cls, value: Any) -> Any:
        return _clamp(value)


class EscalationSummary(BaseModel):
    """Operator hand-off note."""

    model_config = ConfigDict(extra="ignore")

    summary: str
    suggested_answer: str | None = None
