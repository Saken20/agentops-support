from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from openai import AsyncOpenAI
from pydantic import BaseModel

from agentops.core.config import Settings
from agentops.core.errors import EmbeddingsUnavailableError, LLMError, LLMStructuredOutputError
from agentops.core.protocols import LLMClient
from agentops.core.types import Intent, Language, LLMUsage, Message, Role, RouterDecision
from agentops.llm import FakeLLM, FakeRule, OpenAICompatLLM, build_llm
from agentops.llm.base import extract_json, strip_think, with_system_suffix
from agentops.llm.usage import compute_cost, sum_usage, usage_scope


class Answer(BaseModel):
    text: str
    score: float


# ----------------------------------------------------------------- helpers


def test_strip_think() -> None:
    assert strip_think("<think>hmm\nlong</think>\n\nHello") == "Hello"
    assert strip_think("Hi <THINK>x</THINK> there") == "Hi  there"
    assert strip_think("answer <think>truncated reasoning") == "answer"


@pytest.mark.parametrize(
    "raw",
    [
        '{"a": 1}',
        '```json\n{"a": 1}\n```',
        '<think>plan</think>Sure! {"a": 1} done',
    ],
)
def test_extract_json(raw: str) -> None:
    assert json.loads(extract_json(raw)) == {"a": 1}


def test_with_system_suffix() -> None:
    msgs = with_system_suffix([{"role": "system", "content": "S"}], "X")
    assert msgs == [{"role": "system", "content": "S\n\nX"}]
    msgs = with_system_suffix([{"role": "user", "content": "u"}], "X")
    assert msgs[0] == {"role": "system", "content": "X"}


def test_cost_and_sum_usage() -> None:
    assert compute_cost(1000, 500, per_1k_prompt=0.1, per_1k_completion=0.2) == pytest.approx(0.2)
    total = sum_usage(
        [
            LLMUsage(model="m", prompt_tokens=1, completion_tokens=2, cost_usd=0.1),
            LLMUsage(model="m", prompt_tokens=3, completion_tokens=4, cost_usd=0.2),
        ]
    )
    assert total.total_tokens == 10 and total.cost_usd == pytest.approx(0.3)


# ----------------------------------------------------------------- FakeLLM


def test_fake_satisfies_protocol(fake_llm: FakeLLM) -> None:
    assert isinstance(fake_llm, LLMClient)


async def test_fake_resolution_order() -> None:
    llm = FakeLLM(rules=[FakeRule(r"привет", "rule-hit")], default="dflt")
    llm.push("scripted")
    assert (await llm.chat([{"role": "user", "content": "привет"}])).content == "scripted"
    assert (await llm.chat([{"role": "user", "content": "привет"}])).content == "rule-hit"
    assert (await llm.chat([{"role": "user", "content": "other"}], tag="x")).content == "dflt"
    assert [c.tag for c in llm.calls] == ["", "", "x"]
    assert llm.calls[0].last_user == "привет"


async def test_fake_rule_filters_and_callables() -> None:
    llm = FakeLLM(default=None)
    llm.add_rule(".*", {"text": "structured", "score": 1}, schema="Answer")
    llm.add_rule(".*", lambda msgs: f"echo:{msgs[-1]['content']}", tag="echo")
    parsed, _resp = await llm.chat_structured([Message(role=Role.USER, content="q")], Answer)
    assert parsed == Answer(text="structured", score=1.0)
    assert llm.calls[-1].json_mode and llm.calls[-1].schema == "Answer"
    assert (await llm.chat([{"role": "user", "content": "hi"}], tag="echo")).content == "echo:hi"
    with pytest.raises(LLMError):
        await llm.chat([{"role": "user", "content": "hi"}], tag="nothing")


async def test_fake_structured_repair_then_success() -> None:
    llm = FakeLLM(script=["not json at all", '{"text": "ok", "score": 0.5}'])
    with usage_scope() as bucket:
        parsed, resp = await llm.chat_structured([{"role": "user", "content": "q"}], Answer)
    assert parsed.text == "ok"
    assert len(llm.calls) == 2 and len(bucket) == 2
    # repair prompt carries the previous bad answer and the validation error
    assert llm.calls[1].messages[-2] == {"role": "assistant", "content": "not json at all"}
    assert "not valid" in llm.calls[1].messages[-1]["content"]
    assert resp.usage.total_tokens == sum(u.total_tokens for u in bucket)


async def test_fake_structured_gives_up() -> None:
    llm = FakeLLM(script=["{}", '{"text": 1}'])
    with pytest.raises(LLMStructuredOutputError) as exc_info:
        await llm.chat_structured([{"role": "user", "content": "q"}], Answer, retries=1)
    assert exc_info.value.raw_output == '{"text": 1}'


@pytest.mark.parametrize(
    ("text", "intent", "lang"),
    [
        ("Какой статус моей заявки APP-000001?", Intent.APPLICATION_STATUS, Language.RU),
        ("Менің өтінімім қандай статуста?", Intent.APPLICATION_STATUS, Language.KK),
        ("I want to talk to a human operator", Intent.HUMAN_REQUEST, Language.EN),
        ("Это ужасный сервис, хочу оставить жалобу", Intent.COMPLAINT, Language.RU),
        ("Did my payment go through?", Intent.PAYMENT_STATUS, Language.EN),
        ("Как стать резидентом?", Intent.FAQ, Language.RU),
        ("Расскажи анекдот", Intent.IRRELEVANT, Language.RU),
    ],
)
async def test_fake_keyword_router(text: str, intent: Intent, lang: Language) -> None:
    decision, _ = await FakeLLM().chat_structured(
        [{"role": "user", "content": text}], RouterDecision, tag="router"
    )
    assert decision.intent is intent
    assert decision.language is lang


async def test_fake_embed_deterministic() -> None:
    llm = FakeLLM(embed_dim=32)
    a, b = await llm.embed(["x y", "x y"])
    assert a == b and len(a) == 32
    assert llm.embed_calls == [["x y", "x y"]]


def test_build_llm_factory(settings: Settings) -> None:
    assert isinstance(build_llm(settings), FakeLLM)
    real = Settings(_env_file=None, llm_provider="openai_compat")
    assert isinstance(build_llm(real), OpenAICompatLLM)


# ----------------------------------------------------------------- OpenAICompatLLM


class _Recorder:
    def __init__(self, responses: list[httpx.Response]) -> None:
        self.responses = responses
        self.requests: list[dict[str, Any]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content))
        return self.responses.pop(0)


def _completion(content: str, prompt: int = 10, completion: int = 5) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "c1",
            "object": "chat.completion",
            "created": 0,
            "model": "qwen3:1.7b",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": content},
                }
            ],
            "usage": {
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "total_tokens": prompt + completion,
            },
        },
    )


def _client(rec: _Recorder) -> AsyncOpenAI:
    return AsyncOpenAI(
        base_url="http://llm.test/v1",
        api_key="k",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(rec)),
    )


class _UpperMasker:
    def find(self, text: str) -> list[Any]:
        return []

    def mask(self, text: str) -> str:
        return text.replace("900101400013", "[IIN]")


def _settings(**kw: Any) -> Settings:
    base: dict[str, Any] = {
        "llm_model": "qwen3:1.7b",
        "llm_cost_per_1k_prompt_usd": 1.0,
        "llm_cost_per_1k_completion_usd": 2.0,
    }
    base.update(kw)
    return Settings(_env_file=None, **base)


async def test_client_chat_usage_think_and_no_think() -> None:
    rec = _Recorder([_completion("<think>reason</think>Сәлем!", prompt=1000, completion=500)])
    llm = OpenAICompatLLM(_settings(), client=_client(rec))
    with usage_scope() as bucket:
        resp = await llm.chat([{"role": "user", "content": "hi"}], tag="faq")
    assert resp.content == "Сәлем!" and resp.raw_content is not None
    assert "<think>" in resp.raw_content
    assert resp.usage.prompt_tokens == 1000 and resp.usage.cost_usd == pytest.approx(2.0)
    assert resp.usage.latency_ms >= 0 and bucket == [resp.usage]
    sent = rec.requests[0]
    assert sent["messages"][0] == {"role": "system", "content": "/no_think"}
    assert "response_format" not in sent


async def test_client_structured_json_mode_and_repair() -> None:
    rec = _Recorder([_completion("oops"), _completion('{"text": "fine", "score": 0.9}')])
    llm = OpenAICompatLLM(_settings(llm_model="llama3"), client=_client(rec))
    parsed, resp = await llm.chat_structured(
        [{"role": "system", "content": "S"}, {"role": "user", "content": "q"}], Answer
    )
    assert parsed.text == "fine"
    assert rec.requests[0]["response_format"] == {"type": "json_object"}
    assert "JSON Schema" in rec.requests[0]["messages"][0]["content"]
    assert "/no_think" not in rec.requests[0]["messages"][0]["content"]
    assert resp.usage.prompt_tokens == 20  # summed across both attempts


async def test_client_falls_back_when_json_mode_rejected() -> None:
    rec = _Recorder(
        [
            httpx.Response(400, json={"error": {"message": "bad response_format"}}),
            _completion('{"text": "t", "score": 0}'),
        ]
    )
    llm = OpenAICompatLLM(_settings(), client=_client(rec))
    parsed, _ = await llm.chat_structured([{"role": "user", "content": "q"}], Answer)
    assert parsed.score == 0
    assert "response_format" not in rec.requests[1]
    assert llm._json_mode_supported is False


async def test_client_masks_pii_for_external_endpoint() -> None:
    rec = _Recorder([_completion("ok"), _completion("ok")])
    ext = OpenAICompatLLM(
        _settings(llm_base_url="https://api.example.com/v1"),
        masker=_UpperMasker(),
        client=_client(rec),
    )
    await ext.chat([{"role": "user", "content": "мой ИИН 900101400013"}])
    assert rec.requests[0]["messages"][-1]["content"] == "мой ИИН [IIN]"
    local = OpenAICompatLLM(_settings(), masker=_UpperMasker(), client=_client(rec))
    await local.chat([{"role": "user", "content": "мой ИИН 900101400013"}])
    assert "900101400013" in rec.requests[1]["messages"][-1]["content"]


async def test_client_wraps_errors() -> None:
    rec = _Recorder([httpx.Response(500, json={"error": {"message": "boom"}})])
    llm = OpenAICompatLLM(_settings(), client=_client(rec))
    with pytest.raises(LLMError):
        await llm.chat([{"role": "user", "content": "q"}])


async def test_client_embeddings() -> None:
    llm = OpenAICompatLLM(_settings(embed_model=None), client=_client(_Recorder([])))
    with pytest.raises(EmbeddingsUnavailableError):
        await llm.embed(["x"])

    rec = _Recorder(
        [
            httpx.Response(
                200,
                json={
                    "object": "list",
                    "model": "e",
                    "data": [
                        {"object": "embedding", "index": 1, "embedding": [0.0, 1.0]},
                        {"object": "embedding", "index": 0, "embedding": [1.0, 0.0]},
                    ],
                    "usage": {"prompt_tokens": 2, "total_tokens": 2},
                },
            )
        ]
    )
    llm = OpenAICompatLLM(
        _settings(embed_model="e"), client=_client(_Recorder([])), embed_client=_client(rec)
    )
    assert await llm.embed(["a", "b"]) == [[1.0, 0.0], [0.0, 1.0]]
    assert rec.requests[0]["model"] == "e"


async def test_client_disables_qwen3_reasoning_and_drops_param_if_rejected() -> None:
    rec = _Recorder(
        [
            _completion("a"),
            httpx.Response(400, json={"error": {"message": "unknown reasoning_effort"}}),
            _completion("b"),
            _completion("c"),
        ]
    )
    llm = OpenAICompatLLM(_settings(), client=_client(rec))
    await llm.chat([{"role": "user", "content": "q"}])
    assert rec.requests[0]["reasoning_effort"] == "none"
    resp = await llm.chat([{"role": "user", "content": "q"}])
    assert resp.content == "b" and "reasoning_effort" not in rec.requests[2]
    assert llm._reasoning_param_supported is False
    other = OpenAICompatLLM(_settings(llm_model="llama3"), client=_client(rec))
    await other.chat([{"role": "user", "content": "q"}])
    assert "reasoning_effort" not in rec.requests[3]
