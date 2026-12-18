from __future__ import annotations

import json

import httpx
import pytest
from openai import AsyncOpenAI
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agentops.core import telemetry as tm
from agentops.core.config import Settings
from agentops.core.logging import set_pii_masker
from agentops.llm import client as llm_client_mod
from agentops.llm.client import OpenAICompatLLM


class _Masker:
    def find(self, text: str) -> list[object]:
        return []

    def mask(self, text: str) -> str:
        return text.replace("+77011234567", "[PHONE]")


def test_masked_json_uses_installed_masker() -> None:
    assert json.loads(tm.masked_json({"phone": "+77011234567"})) == {"phone": "+77011234567"}
    set_pii_masker(_Masker())  # type: ignore[arg-type]
    try:
        assert json.loads(tm.masked_json({"phone": "+77011234567"})) == {"phone": "[PHONE]"}
    finally:
        set_pii_masker(None)


def test_current_trace_id() -> None:
    assert tm.current_trace_id() is None
    tracer = TracerProvider().get_tracer("t")
    with tracer.start_as_current_span("s"):
        tid = tm.current_trace_id()
    assert tid is not None and len(tid) == 32


async def test_llm_client_emits_span(monkeypatch: pytest.MonkeyPatch) -> None:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(llm_client_mod, "_tracer", provider.get_tracer("agentops.llm"))

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "c",
                "object": "chat.completion",
                "created": 0,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "hi"},
                    }
                ],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
            },
        )

    client = AsyncOpenAI(
        base_url="http://llm.test/v1",
        api_key="k",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    llm = OpenAICompatLLM(Settings(_env_file=None, llm_model="m"), client=client)
    await llm.chat([{"role": "user", "content": "q"}], tag="router")

    (span,) = exporter.get_finished_spans()
    assert span.name == "llm.chat router"
    attrs = dict(span.attributes or {})
    assert attrs[tm.ATTR_LLM_INPUT_TOKENS] == 3
    assert attrs[tm.ATTR_LLM_OUTPUT_TOKENS] == 2
    assert attrs[tm.ATTR_LLM_TAG] == "router"
    assert tm.ATTR_COST_USD in attrs and tm.ATTR_LATENCY_MS in attrs
