"""Shared LLM client logic: message normalisation, <think> stripping, JSON extraction,
and schema-validated structured output with repair retries.

Concrete clients only implement ``_complete``; real and fake clients therefore share
exactly the same structured-output behaviour.
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from agentops.core.errors import LLMStructuredOutputError
from agentops.core.protocols import ChatInput
from agentops.core.types import LLMResponse, Message
from agentops.llm.usage import sum_usage

T = TypeVar("T", bound=BaseModel)

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_OPEN = re.compile(r"<think>.*", re.DOTALL | re.IGNORECASE)
_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)

JSON_INSTRUCTION = (
    "Respond ONLY with a single JSON object, no prose and no markdown, "
    "that validates against this JSON Schema:\n{schema}"
)
REPAIR_INSTRUCTION = (
    "Your previous reply was not valid for the schema. Error:\n{error}\n"
    "Reply again with ONLY the corrected JSON object."
)


def strip_think(text: str) -> str:
    """Remove qwen3-style reasoning blocks, including an unterminated trailing one."""
    text = _THINK_BLOCK.sub("", text)
    text = _THINK_OPEN.sub("", text)
    return text.strip()


def extract_json(text: str) -> str:
    """Best-effort: strip think/fences, else take the outermost {...} span."""
    text = strip_think(text)
    fenced = _FENCE.match(text)
    if fenced:
        text = fenced.group(1).strip()
    try:
        json.loads(text)
        return text
    except ValueError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        return text[start : end + 1]
    return text


def normalize_messages(messages: ChatInput) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for m in messages:
        if isinstance(m, Message):
            out.append(m.to_openai())
        else:
            out.append({k: str(v) for k, v in m.items()})
    return out


def schema_prompt(schema: type[BaseModel]) -> str:
    return JSON_INSTRUCTION.format(
        schema=json.dumps(schema.model_json_schema(), ensure_ascii=False, separators=(",", ":"))
    )


def with_system_suffix(messages: list[dict[str, str]], suffix: str) -> list[dict[str, str]]:
    """Append ``suffix`` to the first system message, or prepend a new one."""
    msgs = [dict(m) for m in messages]
    if msgs and msgs[0].get("role") == "system":
        msgs[0]["content"] = f"{msgs[0]['content']}\n\n{suffix}"
    else:
        msgs.insert(0, {"role": "system", "content": suffix})
    return msgs


class BaseLLM(ABC):
    model: str

    @abstractmethod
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
        """One request to the backend. Must strip <think> and record usage."""

    @abstractmethod
    async def embed(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def chat(
        self,
        messages: ChatInput,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
        tag: str = "",
    ) -> LLMResponse:
        return await self._complete(
            normalize_messages(messages),
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
            tag=tag,
            schema=None,
        )

    async def chat_structured(
        self,
        messages: ChatInput,
        schema: type[T],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        retries: int = 1,
        tag: str = "",
    ) -> tuple[T, LLMResponse]:
        msgs = with_system_suffix(normalize_messages(messages), schema_prompt(schema))
        responses: list[LLMResponse] = []
        last_error = ""
        for _attempt in range(retries + 1):
            resp = await self._complete(
                msgs,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=True,
                tag=tag,
                schema=schema,
            )
            responses.append(resp)
            candidate = extract_json(resp.content)
            try:
                parsed = schema.model_validate_json(candidate)
            except (ValidationError, ValueError) as exc:
                last_error = str(exc)[:1000]
                msgs = [
                    *msgs,
                    {"role": "assistant", "content": resp.content},
                    {"role": "user", "content": REPAIR_INSTRUCTION.format(error=last_error)},
                ]
                continue
            total = sum_usage([r.usage for r in responses], model=resp.usage.model)
            return parsed, resp.model_copy(update={"usage": total})
        raise LLMStructuredOutputError(
            f"{schema.__name__}: invalid output after {retries + 1} attempt(s): {last_error}",
            raw_output=responses[-1].content if responses else "",
        )
