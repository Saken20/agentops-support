"""OpenAI-compatible async LLM client (Ollama /v1, vLLM, or a hosted API).

Per call it records tokens, latency and cost (``usage_scope`` + an OTel span), strips
qwen3 ``<think>`` output, and masks PII before the request leaves the host when the
endpoint is external (``Settings.should_mask_llm_input``).
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import openai
from openai import AsyncOpenAI
from opentelemetry import trace
from pydantic import BaseModel

from agentops.core import telemetry as tm
from agentops.core.config import Settings, get_settings
from agentops.core.errors import EmbeddingsUnavailableError, LLMError
from agentops.core.protocols import PIIMasker
from agentops.core.types import LLMResponse, LLMUsage
from agentops.llm.base import BaseLLM, strip_think
from agentops.llm.usage import compute_cost, record_usage

_tracer = trace.get_tracer("agentops.llm")

NO_THINK = "/no_think"


class OpenAICompatLLM(BaseLLM):
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        masker: PIIMasker | None = None,
        client: AsyncOpenAI | None = None,
        embed_client: AsyncOpenAI | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        s = self.settings
        self.model = s.llm_model
        self.masker = masker
        self._client = client or AsyncOpenAI(
            base_url=s.llm_base_url,
            api_key=s.llm_api_key.get_secret_value(),
            timeout=s.llm_timeout_s,
            max_retries=s.llm_max_retries,
        )
        self._embed_client = embed_client
        # json_object is not supported by every server; remember after the first refusal
        self._json_mode_supported = True
        # Ollama ignores "/no_think" in recent versions; reasoning_effort="none" really disables it
        self._reasoning_param_supported = True

    # ------------------------------------------------------------------ helpers

    def _prepare(self, messages: list[dict[str, str]]) -> list[dict[str, str]]:
        msgs = [dict(m) for m in messages]
        if self.masker is not None and self.settings.should_mask_llm_input:
            for m in msgs:
                m["content"] = self.masker.mask(m["content"])
        if self._thinking_model:
            if msgs and msgs[0]["role"] == "system":
                if NO_THINK not in msgs[0]["content"]:
                    msgs[0]["content"] = f"{msgs[0]['content']}\n{NO_THINK}"
            else:
                msgs.insert(0, {"role": "system", "content": NO_THINK})
        return msgs

    @property
    def _thinking_model(self) -> bool:
        return self.settings.llm_disable_thinking and "qwen3" in self.model.lower()

    def _usage(self, prompt: int, completion: int, latency_ms: float) -> LLMUsage:
        s = self.settings
        return LLMUsage(
            model=self.model,
            prompt_tokens=prompt,
            completion_tokens=completion,
            latency_ms=round(latency_ms, 3),
            cost_usd=compute_cost(
                prompt,
                completion,
                per_1k_prompt=s.llm_cost_per_1k_prompt_usd,
                per_1k_completion=s.llm_cost_per_1k_completion_usd,
            ),
        )

    # ------------------------------------------------------------------ API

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
        s = self.settings
        msgs = self._prepare(messages)
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": msgs,
            "temperature": s.llm_temperature if temperature is None else temperature,
            "max_tokens": max_tokens or s.llm_max_tokens,
        }
        use_json = json_mode and self._json_mode_supported
        if use_json:
            kwargs["response_format"] = {"type": "json_object"}
        use_reasoning = self._thinking_model and self._reasoning_param_supported
        if use_reasoning:
            kwargs["reasoning_effort"] = "none"

        with _tracer.start_as_current_span(f"{tm.SPAN_LLM_CHAT} {tag}".strip()) as span:
            span.set_attribute(tm.ATTR_LLM_SYSTEM, "openai_compatible")
            span.set_attribute(tm.ATTR_LLM_MODEL, self.model)
            span.set_attribute(tm.ATTR_LLM_TAG, tag)
            span.set_attribute(tm.ATTR_LLM_JSON_MODE, use_json)
            if schema is not None:
                span.set_attribute(tm.ATTR_LLM_SCHEMA, schema.__name__)
            started = time.perf_counter()
            try:
                completion = await self._client.chat.completions.create(**kwargs)
            except openai.BadRequestError as exc:
                if not (use_json or use_reasoning):
                    raise LLMError(f"LLM request rejected: {exc}") from exc
                # retry once without the optional params, then rely on prompt + parser
                if use_json:
                    self._json_mode_supported = False
                if use_reasoning:
                    self._reasoning_param_supported = False
                kwargs.pop("response_format", None)
                kwargs.pop("reasoning_effort", None)
                try:
                    completion = await self._client.chat.completions.create(**kwargs)
                except openai.OpenAIError as exc2:
                    raise LLMError(f"LLM request failed: {exc2}") from exc2
            except openai.OpenAIError as exc:
                span.record_exception(exc)
                raise LLMError(f"LLM request failed: {exc}") from exc
            latency_ms = (time.perf_counter() - started) * 1000

            choice = completion.choices[0] if completion.choices else None
            raw = (choice.message.content if choice else None) or ""
            u = completion.usage
            usage = self._usage(
                u.prompt_tokens if u else 0, u.completion_tokens if u else 0, latency_ms
            )
            span.set_attribute(tm.ATTR_LLM_INPUT_TOKENS, usage.prompt_tokens)
            span.set_attribute(tm.ATTR_LLM_OUTPUT_TOKENS, usage.completion_tokens)
            span.set_attribute(tm.ATTR_LATENCY_MS, usage.latency_ms)
            span.set_attribute(tm.ATTR_COST_USD, usage.cost_usd)

        record_usage(usage)
        return LLMResponse(
            content=strip_think(raw),
            usage=usage,
            raw_content=raw,
            finish_reason=choice.finish_reason if choice else None,
        )

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        s = self.settings
        if not s.embed_model:
            raise EmbeddingsUnavailableError("EMBED_MODEL is not configured")
        if self._embed_client is None:
            key = s.embed_api_key or s.llm_api_key
            self._embed_client = AsyncOpenAI(
                base_url=s.effective_embed_base_url,
                api_key=key.get_secret_value(),
                timeout=s.llm_timeout_s,
                max_retries=s.llm_max_retries,
            )
        inputs = list(texts)
        if self.masker is not None and s.should_mask_llm_input:
            inputs = [self.masker.mask(t) for t in inputs]
        with _tracer.start_as_current_span(tm.SPAN_LLM_EMBED) as span:
            span.set_attribute(tm.ATTR_LLM_MODEL, s.embed_model)
            span.set_attribute("agentops.embed.count", len(inputs))
            try:
                resp = await self._embed_client.embeddings.create(model=s.embed_model, input=inputs)
            except openai.OpenAIError as exc:
                span.record_exception(exc)
                raise LLMError(f"embedding request failed: {exc}") from exc
        return [list(d.embedding) for d in sorted(resp.data, key=lambda d: d.index)]
