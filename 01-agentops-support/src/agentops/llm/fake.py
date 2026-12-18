"""Deterministic FakeLLM for tests and offline evals.

Response resolution order for each call:
  1. scripted queue (``push`` / ``script=``), FIFO
  2. ``rules``: first FakeRule whose regex matches the last user message
     (optionally restricted to a schema name and/or tag)
  3. ``structured_defaults[schema.__name__]`` for chat_structured calls
  4. built-in keyword router for the ``RouterDecision`` schema
  5. ``default``

A response may be a str, a dict (JSON-encoded), or a callable taking the request
messages and returning str | dict. Every call is recorded in ``calls``.
"""

from __future__ import annotations

import json
import re
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from agentops.core.embeddings import hash_embed_many
from agentops.core.errors import LLMError
from agentops.core.lang import detect_language
from agentops.core.types import Intent, LLMResponse, LLMUsage
from agentops.llm.base import BaseLLM, strip_think
from agentops.llm.usage import record_usage

FakeResponse = str | dict[str, Any] | Callable[[list[dict[str, str]]], "str | dict[str, Any]"]


@dataclass
class FakeRule:
    pattern: str
    response: FakeResponse
    schema: str | None = None  # match only chat_structured calls for this schema name
    tag: str | None = None  # match only calls with this tag
    flags: int = re.IGNORECASE

    def matches(self, text: str, schema: str | None, tag: str) -> bool:
        if self.schema is not None and self.schema != schema:
            return False
        if self.tag is not None and self.tag != tag:
            return False
        return re.search(self.pattern, text, self.flags) is not None


@dataclass
class FakeCall:
    messages: list[dict[str, str]]
    tag: str
    schema: str | None
    json_mode: bool
    response: str = ""

    @property
    def last_user(self) -> str:
        return last_user_text(self.messages)


def last_user_text(messages: Sequence[dict[str, str]]) -> str:
    for m in reversed(messages):
        if m.get("role") == "user":
            return m.get("content", "")
    return ""


# keyword -> intent, checked in order; first hit wins (complaint before status etc.)
_INTENT_KEYWORDS: list[tuple[Intent, tuple[str, ...]]] = [
    (
        Intent.HUMAN_REQUEST,
        ("оператор", "человек", "менеджер", "operator", "human", "real person", "адаммен", "маман"),
    ),
    (
        Intent.COMPLAINT,
        (
            "жалоб",
            "пожаловаться",
            "пожалуюсь",
            "ужасн",
            "безобраз",
            "недоволен",
            "complain",
            "terrible",
            "awful",
            "шағым",
            "наразы",
        ),
    ),
    (Intent.PAYMENT_STATUS, ("оплат", "платеж", "платёж", "payment", "paid", "төлем")),
    (Intent.APPLICATION_STATUS, ("статус", "заявк", "status", "application", "өтінім")),
    (
        Intent.BOOK_SLOT,
        ("запис", "консультац", "слот", "book", "appointment", "slot", "кеңес", "жазыл"),
    ),
    (
        Intent.CREATE_TICKET,
        ("обращени", "тикет", "ticket", "проблем", "не работает", "issue", "өтініш", "мәселе"),
    ),
    (
        Intent.IRRELEVANT,
        (
            "погод",
            "анекдот",
            "рецепт",
            "weather",
            "joke",
            "recipe",
            "football",
            "футбол",
            "ауа райы",
        ),
    ),
]


def keyword_router(messages: list[dict[str, str]]) -> dict[str, Any]:
    """Deterministic RouterDecision used when no rule matches (baseline for evals)."""
    text = last_user_text(messages)
    low = text.lower()
    lang, _ = detect_language(text)
    for intent, words in _INTENT_KEYWORDS:
        if any(w in low for w in words):
            return {
                "intent": intent.value,
                "language": lang.value,
                "confidence": 0.9,
                "reasoning": "keyword match",
            }
    return {
        "intent": Intent.FAQ.value,
        "language": lang.value,
        "confidence": 0.7,
        "reasoning": "default faq",
    }


BUILTIN_STRUCTURED: dict[str, FakeResponse] = {"RouterDecision": keyword_router}


class FakeLLM(BaseLLM):
    def __init__(
        self,
        rules: Iterable[FakeRule] = (),
        *,
        script: Iterable[FakeResponse] = (),
        structured_defaults: dict[str, FakeResponse] | None = None,
        default: FakeResponse | None = "OK",
        model: str = "fake-llm",
        embed_dim: int = 384,
        cost_per_1k_tokens: float = 0.0,
    ) -> None:
        self.model = model
        self.rules: list[FakeRule] = list(rules)
        self._script: deque[FakeResponse] = deque(script)
        self.structured_defaults = {**BUILTIN_STRUCTURED, **(structured_defaults or {})}
        self.default = default
        self.embed_dim = embed_dim
        self.cost_per_1k_tokens = cost_per_1k_tokens
        self.calls: list[FakeCall] = []
        self.embed_calls: list[list[str]] = []

    # ------------------------------------------------------------------ configuration

    def push(self, *responses: FakeResponse) -> None:
        """Queue responses returned (FIFO) before any rule is consulted."""
        self._script.extend(responses)

    def add_rule(
        self,
        pattern: str,
        response: FakeResponse,
        *,
        schema: str | None = None,
        tag: str | None = None,
    ) -> None:
        self.rules.append(FakeRule(pattern, response, schema=schema, tag=tag))

    def calls_for(self, tag: str) -> list[FakeCall]:
        return [c for c in self.calls if c.tag == tag]

    # ------------------------------------------------------------------ backend

    def _resolve(
        self, messages: list[dict[str, str]], schema: str | None, tag: str
    ) -> FakeResponse:
        if self._script:
            return self._script.popleft()
        text = last_user_text(messages)
        for rule in self.rules:
            if rule.matches(text, schema, tag):
                return rule.response
        if schema is not None and schema in self.structured_defaults:
            return self.structured_defaults[schema]
        if self.default is not None:
            return self.default
        raise LLMError(f"FakeLLM: no response configured (tag={tag!r}, schema={schema!r})")

    async def _complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None,
        max_tokens: int | None,
        json_mode: bool,
        tag: str,
        schema: type[BaseModel] | None,
    ) -> LLMResponse:
        schema_name = schema.__name__ if schema is not None else None
        resp = self._resolve(messages, schema_name, tag)
        if callable(resp):
            resp = resp(messages)
        raw = resp if isinstance(resp, str) else json.dumps(resp, ensure_ascii=False)

        prompt_tokens = sum(len(m.get("content", "")) for m in messages) // 4 + 1
        completion_tokens = len(raw) // 4 + 1
        usage = LLMUsage(
            model=self.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=0.0,
            cost_usd=round((prompt_tokens + completion_tokens) / 1000 * self.cost_per_1k_tokens, 8),
        )
        self.calls.append(FakeCall(list(messages), tag, schema_name, json_mode, raw))
        record_usage(usage)
        return LLMResponse(
            content=strip_think(raw), usage=usage, raw_content=raw, finish_reason="stop"
        )

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.embed_calls.append(list(texts))
        return hash_embed_many(texts, self.embed_dim)
