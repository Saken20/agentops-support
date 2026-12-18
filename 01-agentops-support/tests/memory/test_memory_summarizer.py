"""Rolling summary: triggers on threshold crossings, keeps language, survives LLM failures."""

from __future__ import annotations

from typing import Any

import pytest

from agentops.core.config import Settings
from agentops.core.errors import LLMError
from agentops.core.protocols import Summarizer
from agentops.core.types import Message, Role
from agentops.llm.fake import FakeLLM
from agentops.memory import ConversationSummarizer, InMemoryMemoryStore
from agentops.memory.summarizer import SUMMARY_MAX_CHARS, window_texts


@pytest.fixture
def cfg(settings: Settings) -> Settings:
    return settings.model_copy(update={"memory_summary_threshold": 4})


@pytest.fixture
def store() -> InMemoryMemoryStore:
    return InMemoryMemoryStore(window=10)


async def fill(store: InMemoryMemoryStore, n: int, text: str = "Статус заявки APP-000001?") -> None:
    for i in range(n):
        role = Role.USER if i % 2 == 0 else Role.ASSISTANT
        await store.append("c", Message(role=role, content=text if role is Role.USER else "ok"))


async def test_summarises_once_per_threshold_bucket(
    cfg: Settings, store: InMemoryMemoryStore
) -> None:
    llm = FakeLLM(default="Пользователь спросил про APP-000001.")
    summarizer = ConversationSummarizer(llm, store, cfg)
    assert isinstance(summarizer, Summarizer)
    await fill(store, 3)
    assert await summarizer.maybe_summarize("c") is None
    await fill(store, 2)  # count 5 crosses 4
    assert await summarizer.maybe_summarize("c") == "Пользователь спросил про APP-000001."
    assert await store.get_summary("c") == "Пользователь спросил про APP-000001."
    assert await summarizer.maybe_summarize("c") is None  # same bucket
    call = llm.calls_for("memory_summary")[0]
    assert "Russian" in call.messages[0]["content"]
    assert call.messages[-1]["content"] == "Write the updated summary now."
    await fill(store, 3)  # count 8 -> next bucket, previous summary is fed back
    assert await summarizer.maybe_summarize("c") is not None
    second = llm.calls_for("memory_summary")[1]
    assert second.messages[1]["content"].startswith("Previous summary:")
    # only the messages since the last summary are re-read
    dialog = second.messages[2:-1]
    assert len([m for m in dialog if m["role"] in ("user", "assistant")]) == 4


async def test_kazakh_dialog_gets_kazakh_summary(cfg: Settings, store: InMemoryMemoryStore) -> None:
    llm = FakeLLM()
    await fill(store, 4, "Өтінімімнің мәртебесі қандай?")
    await ConversationSummarizer(llm, store, cfg).maybe_summarize("c")
    assert "Kazakh" in llm.calls[0].messages[0]["content"]


async def test_restart_with_existing_summary_waits(
    cfg: Settings, store: InMemoryMemoryStore
) -> None:
    llm = FakeLLM()
    await fill(store, 5)
    await store.set_summary("c", "old")
    summarizer = ConversationSummarizer(llm, store, cfg)
    assert await summarizer.maybe_summarize("c") is None
    assert llm.calls == []
    await fill(store, 3)
    assert await summarizer.maybe_summarize("c") == "OK"


@pytest.mark.parametrize("response", ["   ", None])
async def test_failures_keep_previous_summary(
    cfg: Settings, store: InMemoryMemoryStore, response: Any
) -> None:
    def explode(_messages: list[dict[str, str]]) -> str:
        raise LLMError("down")

    llm = FakeLLM(default=response if response is not None else explode)
    await store.set_summary("c", "keep")
    summarizer = ConversationSummarizer(llm, store, cfg)
    summarizer._done["c"] = 0
    await fill(store, 4)
    assert await summarizer.maybe_summarize("c") is None
    assert await store.get_summary("c") == "keep"


async def test_summary_is_truncated(cfg: Settings, store: InMemoryMemoryStore) -> None:
    llm = FakeLLM(default="x" * 2000)
    await fill(store, 4)
    out = await ConversationSummarizer(llm, store, cfg).maybe_summarize("c")
    assert out is not None and len(out) == SUMMARY_MAX_CHARS


def test_window_texts_skips_blocked_and_tool_messages() -> None:
    msgs = [
        Message(role=Role.USER, content="a"),
        Message(role=Role.USER, content="evil", name="blocked"),
        Message(role=Role.TOOL, content="t", name="x"),
        Message(role=Role.SYSTEM, content="s"),
        Message(role=Role.ASSISTANT, content="b"),
    ]
    assert window_texts(msgs) == [("user", "a"), ("assistant", "b")]


def test_threshold_is_at_least_one(settings: Settings, store: InMemoryMemoryStore) -> None:
    zero = settings.model_copy(update={"memory_summary_threshold": 0})
    assert ConversationSummarizer(FakeLLM(), store, zero).threshold == 1
    assert ConversationSummarizer(FakeLLM(), store).threshold == settings.memory_summary_threshold
