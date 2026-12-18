"""Test doubles shared by the api/panel/channels/observability tests (no tests here).

Everything is in-process: no docker, no live LLM, SQLite per test.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable
from typing import Any

from sqlalchemy.ext.asyncio import AsyncEngine

from agentops.agents.deps import AgentDeps
from agentops.agents.service import ConversationService
from agentops.agents.testing import KeywordInjectionDetector, KeywordRetriever, SimpleActionPolicy
from agentops.api.container import AppContainer, open_panel_store
from agentops.channels.outbound import ChannelMessenger
from agentops.core.config import Settings
from agentops.core.types import (
    Citation,
    Escalation,
    EscalationReason,
    Intent,
    Language,
    Message,
    PIIKind,
    PIIMatch,
    Route,
    RouterDecision,
    ToolCall,
    ToolResult,
    ToolSpec,
)
from agentops.llm.fake import FakeLLM
from agentops.observability import TracedLLM

_PII = [
    (PIIKind.PHONE, re.compile(r"\+7\d{10}"), "[PHONE]"),
    (PIIKind.EMAIL, re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[EMAIL]"),
]


class FakeMasker:
    def find(self, text: str) -> list[PIIMatch]:
        return [
            PIIMatch(kind=kind, start=m.start(), end=m.end(), value=m.group())
            for kind, rx, _ in _PII
            for m in rx.finditer(text)
        ]

    def mask(self, text: str) -> str:
        for _, rx, placeholder in _PII:
            text = rx.sub(placeholder, text)
        return text


class FakeMemory:
    """Dict-backed MemoryStore."""

    def __init__(self) -> None:
        self.messages: dict[str, list[Message]] = defaultdict(list)
        self.summaries: dict[str, str] = {}
        self.fail = False

    async def append(self, conversation_id: str, message: Message) -> None:
        if self.fail:
            raise RuntimeError("redis down")
        self.messages[conversation_id].append(message)

    async def get_window(self, conversation_id: str, n: int | None = None) -> list[Message]:
        if self.fail:
            raise RuntimeError("redis down")
        msgs = self.messages[conversation_id]
        return list(msgs[-(n or 10) :])

    async def get_summary(self, conversation_id: str) -> str | None:
        return self.summaries.get(conversation_id)

    async def set_summary(self, conversation_id: str, summary: str) -> None:
        self.summaries[conversation_id] = summary

    async def count(self, conversation_id: str) -> int:
        return len(self.messages[conversation_id])

    async def clear(self, conversation_id: str) -> None:
        self.messages.pop(conversation_id, None)


class FakeSummarizer:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def maybe_summarize(self, conversation_id: str) -> str | None:
        self.calls.append(conversation_id)
        return None


class FakeCRM:
    """CRMToolClient returning canned results and recording calls."""

    def __init__(self, results: dict[str, Any] | None = None) -> None:
        self.calls: list[ToolCall] = []
        self.results = results or {}

    async def list_tools(self) -> list[ToolSpec]:
        return [ToolSpec(name="get_application_status"), ToolSpec(name="create_payment")]

    async def call_tool(self, call: ToolCall, *, caller: Any = None) -> ToolResult:
        self.calls.append(call)
        data = self.results.get(call.name, {"ok": True})
        if isinstance(data, ToolResult):
            return data.model_copy(update={"call_id": call.id})
        return ToolResult(call_id=call.id, name=call.name, ok=True, data=data, latency_ms=1.5)


class FakeBot:
    def __init__(self) -> None:
        self.sent: list[tuple[int, str]] = []

    async def send_message(self, chat_id: int, text: str) -> Any:
        self.sent.append((chat_id, text))
        return None


class FakeGraph:
    """Stands in for the compiled LangGraph.

    Routes with the FakeLLM keyword router (so usage is recorded), escalates
    complaints / human requests to the sink, blocks texts containing "ignore previous".
    """

    def __init__(self, llm: Any, sink: Any, masker: FakeMasker) -> None:
        self.llm = llm
        self.sink = sink
        self.masker = masker
        self.states: list[dict[str, Any]] = []
        self.raise_exc: Exception | None = None
        self.hook: Callable[[dict[str, Any]], dict[str, Any]] | None = None

    async def ainvoke(self, input: Any, config: Any = None) -> dict[str, Any]:
        state: dict[str, Any] = dict(input)
        self.states.append(dict(input))  # snapshot of what the service passed in
        if self.raise_exc is not None:
            raise self.raise_exc
        masked = self.masker.mask(state["user_text"])
        state["masked_text"] = masked
        if "ignore previous" in masked.lower():
            return {**state, "blocked": True, "answer": "Blocked.", "language": Language.EN}
        decision, _ = await self.llm.chat_structured(
            [{"role": "user", "content": masked}], RouterDecision, tag="router"
        )
        state.update(
            intent=decision.intent, language=decision.language, confidence=decision.confidence
        )
        if decision.intent in (Intent.COMPLAINT, Intent.HUMAN_REQUEST):
            reason = (
                EscalationReason.COMPLAINT
                if decision.intent is Intent.COMPLAINT
                else EscalationReason.HUMAN_REQUEST
            )
            esc = Escalation(
                conversation_id=state["conversation_id"],
                channel=state["channel"],
                participant_id=state.get("participant_id"),
                reason=reason,
                language=decision.language,
                intent=decision.intent,
                summary=f"User: {masked}",
                suggested_answer="Draft answer",
                user_message=masked,
                trace_id=state.get("trace_id"),
            )
            await self.sink.submit(esc)
            state.update(
                route=Route.ESCALATION,
                escalated=True,
                escalation=esc,
                escalation_reason=reason,
                answer="An operator will reply soon.",
            )
        else:
            state.update(
                route=Route.FAQ_AGENT,
                answer="Review takes 10 business days.",
                citations=[Citation(article_id="KB-0001-en", title="Residency", lang=Language.EN)],
                tool_calls=[ToolCall(id="tc_1", name="get_application_status", args={})],
                tool_results=[ToolResult(call_id="tc_1", name="get_application_status", ok=True)],
            )
        if self.hook is not None:
            state = self.hook(state)
        return state


class TestEnv:
    """Everything a test needs, wired like the production container."""

    __test__ = False  # not a pytest class

    def __init__(
        self,
        container: AppContainer,
        *,
        graph: FakeGraph,
        memory: FakeMemory,
        crm: FakeCRM,
        bot: FakeBot,
        llm: FakeLLM,
        summarizer: FakeSummarizer,
        engine: AsyncEngine,
    ) -> None:
        self.container = container
        self.graph = graph
        self.memory = memory
        self.crm = crm
        self.bot = bot
        self.llm = llm
        self.summarizer = summarizer
        self.engine = engine

    @property
    def store(self) -> Any:
        return self.container.escalations


async def build_test_env(settings: Settings, *, crm: FakeCRM | None = None) -> TestEnv:
    engine, store = await open_panel_store(settings.database_url, settings.training_examples_path)
    masker = FakeMasker()
    memory = FakeMemory()
    llm = FakeLLM(cost_per_1k_tokens=0.5)
    traced = TracedLLM(llm)
    graph = FakeGraph(traced, store, masker)
    summarizer = FakeSummarizer()
    bot = FakeBot()
    crm = crm or FakeCRM()
    messenger = ChannelMessenger(store, bot=bot)
    deps = AgentDeps(
        settings=settings,
        llm=traced,
        retriever=KeywordRetriever([]),
        crm=crm,
        memory=memory,
        masker=masker,
        injection_detector=KeywordInjectionDetector(),
        policy=SimpleActionPolicy(),
        escalation_sink=store,
        summarizer=summarizer,
    )
    # FakeGraph stands in for the LangGraph agents; the service itself is the real one
    service = ConversationService(deps, graph=graph)
    container = AppContainer(
        settings=settings,
        llm=llm,
        retriever=None,
        memory=memory,
        crm=crm,
        masker=masker,
        escalations=store,
        service=service,
        messenger=messenger,
        deps=deps,
        graph=graph,
        summarizer=summarizer,
        engine=engine,
    )
    container._stack.push_async_callback(engine.dispose)
    return TestEnv(
        container,
        graph=graph,
        memory=memory,
        crm=crm,
        bot=bot,
        llm=llm,
        summarizer=summarizer,
        engine=engine,
    )


def make_escalation(
    conversation_id: str = "web:abc",
    *,
    reason: EscalationReason = EscalationReason.COMPLAINT,
    language: Language = Language.RU,
    suggested_answer: str | None = "Здравствуйте! Мы разберёмся.",
    pending: list[ToolCall] | None = None,
    channel: Any = None,
) -> Escalation:
    from agentops.core.types import Channel

    return Escalation(
        conversation_id=conversation_id,
        channel=channel or Channel.WEB,
        participant_id="PRT-00001",
        reason=reason,
        language=language,
        intent=Intent.COMPLAINT,
        summary="Пользователь жалуется на долгое рассмотрение",
        suggested_answer=suggested_answer,
        user_message="Ужасный сервис, позвоните [PHONE]",
        pending_tool_calls=pending or [],
        confidence=0.4,
    )
