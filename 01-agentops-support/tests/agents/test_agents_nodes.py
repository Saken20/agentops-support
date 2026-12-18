"""Edge cases of individual nodes: LLM failures, repair loop, policy outcomes, fallbacks."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from agentops.agents import prompts
from agentops.agents.deps import AgentDeps
from agentops.agents.nodes import AgentNodes, context_messages
from agentops.agents.offline import build_offline_llm
from agentops.agents.service import ConversationService
from agentops.agents.testing import (
    InMemoryCRMToolClient,
    InMemoryEscalationSink,
    SimplePIIMasker,
    build_test_deps,
    tool_specs,
)
from agentops.core.config import Settings
from agentops.core.datasets import CRMSeed, KBArticle
from agentops.core.errors import LLMError
from agentops.core.lang import detect_language
from agentops.core.types import (
    ConversationState,
    EscalationReason,
    IncomingMessage,
    InjectionVerdict,
    Intent,
    Language,
    Message,
    PolicyAction,
    PolicyDecision,
    Role,
    Route,
    ToolCall,
    ToolResult,
    ToolSpec,
    TurnResult,
)
from agentops.llm.fake import FakeLLM

ANY = r"[\s\S]*"


def seq(*items: Any) -> Callable[[list[dict[str, str]]], Any]:
    """FakeLLM responder returning ``items`` in order (last one repeats)."""
    queue = list(items)

    def respond(_messages: list[dict[str, str]]) -> Any:
        return queue.pop(0) if len(queue) > 1 else queue[0]

    return respond


def boom(_messages: list[dict[str, str]]) -> Any:
    raise LLMError("backend down")


def sel(tool: str | None, args: dict[str, Any] | None = None, **kw: Any) -> dict[str, Any]:
    return {"tool": tool, "args": args or {}, "clarification": None, "confidence": 0.9, **kw}


@pytest.fixture
def llm() -> FakeLLM:
    return build_offline_llm()


@pytest.fixture
def deps(
    llm: FakeLLM, sample_kb: list[KBArticle], mini_crm_seed: CRMSeed, settings: Settings
) -> AgentDeps:
    return build_test_deps(llm, articles=sample_kb, seed=mini_crm_seed, settings=settings)


async def ask(
    deps: AgentDeps, text: str, *, participant_id: str | None = None, cid: str = "c1"
) -> TurnResult:
    return await ConversationService(deps).handle(
        IncomingMessage(conversation_id=cid, text=text, participant_id=participant_id)
    )


def sink(deps: AgentDeps) -> InMemoryEscalationSink:
    assert isinstance(deps.escalation_sink, InMemoryEscalationSink)
    return deps.escalation_sink


def crm(deps: AgentDeps) -> InMemoryCRMToolClient:
    assert isinstance(deps.crm, InMemoryCRMToolClient)
    return deps.crm


# --------------------------------------------------------------------------- router


async def test_router_failure_escalates_low_confidence(llm: FakeLLM, deps: AgentDeps) -> None:
    llm.add_rule(ANY, "not json at all", tag="router")
    result = await ask(deps, "Как стать резидентом технопарка?")
    assert result.intent is Intent.FAQ
    assert result.confidence == 0.0
    assert result.escalated
    assert result.escalation_reason is EscalationReason.LOW_CONFIDENCE
    # the unsure FAQ answer becomes the operator's draft when the summary LLM has none
    llm.add_rule(ANY, {"summary": "s", "suggested_answer": None}, tag="escalation_summary")
    await ask(deps, "Как стать резидентом технопарка?", cid="c2")
    assert sink(deps).items[-1].suggested_answer is not None


async def test_router_prior_overrides_unsure_llm(llm: FakeLLM, deps: AgentDeps) -> None:
    llm.add_rule(ANY, {"intent": "faq", "language": "ru", "confidence": 0.3}, tag="router")
    result = await ask(deps, "Статус заявки APP-000001?")
    assert result.intent is Intent.APPLICATION_STATUS
    assert result.route is Route.OPS_AGENT


async def test_router_agreement_boosts_confidence(llm: FakeLLM, deps: AgentDeps) -> None:
    llm.add_rule(
        ANY,
        {"intent": "application_status", "language": "ru", "confidence": 0.4},
        tag="router",
    )
    result = await ask(deps, "Статус заявки APP-000001?", participant_id="PRT-00001")
    assert result.intent is Intent.APPLICATION_STATUS
    assert not result.escalated
    assert result.confidence >= 0.85


async def test_router_language_fallback_to_llm(llm: FakeLLM, deps: AgentDeps) -> None:
    llm.add_rule(ANY, {"intent": "irrelevant", "language": "kk", "confidence": 0.9}, tag="router")
    result = await ask(deps, "?!")
    assert result.language is Language.KK
    assert result.answer == prompts.REFUSAL_MESSAGE[Language.KK]


# --------------------------------------------------------------------------- faq


async def test_faq_uncited_answer_is_capped_and_escalated(llm: FakeLLM, deps: AgentDeps) -> None:
    llm.add_rule(
        ANY,
        {
            "answer": "Подайте заявку в личном кабинете, срок рассмотрения 10 рабочих дней.",
            "cited_article_ids": ["KB-9999-ru"],
            "confidence": 0.95,
        },
        tag="faq_answer",
    )
    result = await ask(deps, "Как стать резидентом технопарка?")
    assert result.citations[0].article_id == "KB-0001-ru"
    assert result.escalated
    assert result.escalation_reason is EscalationReason.LOW_CONFIDENCE


async def test_faq_ungrounded_answer_is_capped(llm: FakeLLM, deps: AgentDeps) -> None:
    llm.add_rule(
        ANY,
        {
            "answer": "Бесплатная парковка доступна круглосуточно всем посетителям здания.",
            "cited_article_ids": ["KB-0001-ru"],
            "confidence": 0.95,
        },
        tag="faq_answer",
    )
    result = await ask(deps, "Как стать резидентом технопарка?")
    assert result.escalated


async def test_faq_wrong_language_is_reasked(llm: FakeLLM, deps: AgentDeps) -> None:
    english = {
        "answer": "Submit an application in your personal account.",
        "cited_article_ids": ["KB-0001-ru"],
        "confidence": 0.9,
    }
    russian = {**english, "answer": "Подайте заявку в личном кабинете."}
    llm.add_rule(ANY, seq(english, russian), tag="faq_answer")
    result = await ask(deps, "Как стать резидентом технопарка?")
    assert result.answer == "Подайте заявку в личном кабинете."
    assert len(llm.calls_for("faq_answer")) == 2
    assert not result.escalated


async def test_faq_persistent_wrong_language_quotes_article(llm: FakeLLM, deps: AgentDeps) -> None:
    english = {
        "answer": "Submit an application in your personal account.",
        "cited_article_ids": ["KB-0001-ru"],
        "confidence": 0.9,
    }
    llm.add_rule(ANY, english, tag="faq_answer")
    result = await ask(deps, "Как стать резидентом технопарка?")
    # never answer in the wrong language: fall back to the article's own sentences
    assert result.language is Language.RU and not result.escalated
    assert [c.article_id for c in result.citations] == ["KB-0001-ru"]
    assert detect_language(result.answer)[0] is Language.RU
    assert result.answer != english["answer"]


async def test_faq_llm_error_escalates(llm: FakeLLM, deps: AgentDeps) -> None:
    llm.add_rule(ANY, boom, tag="faq_answer")
    result = await ask(deps, "Как стать резидентом технопарка?")
    assert result.escalated
    assert result.escalation_reason is EscalationReason.LOW_CONFIDENCE


async def test_faq_retriever_failure_escalates_no_answer(deps: AgentDeps) -> None:
    class Broken:
        async def search(self, query: str, *, lang: Language | None = None, k: int = 4) -> list:
            raise RuntimeError("index missing")

    deps.retriever = Broken()
    result = await ask(deps, "Как стать резидентом технопарка?")
    assert result.escalation_reason is EscalationReason.NO_ANSWER


async def test_answer_pii_is_masked_on_the_way_out(llm: FakeLLM, deps: AgentDeps) -> None:
    llm.add_rule(
        ANY,
        {
            "answer": "Подайте заявку в личном кабинете, вопросы на help@techpark.kz.",
            "cited_article_ids": ["KB-0001-ru"],
            "confidence": 0.9,
        },
        tag="faq_answer",
    )
    result = await ask(deps, "Как стать резидентом технопарка?")
    assert "help@techpark.kz" not in result.answer
    assert "[EMAIL]" in result.answer


# --------------------------------------------------------------------------- ops


async def test_ops_repair_loop_fixes_invalid_args(llm: FakeLLM, deps: AgentDeps) -> None:
    llm.add_rule(
        ANY,
        seq(
            sel("get_application_status", {"application_id": "123"}),
            sel("get_application_status", {"application_id": "APP-000002"}),
        ),
        tag="ops_select",
    )
    result = await ask(deps, "Статус заявки APP-000002?", participant_id="PRT-00002")
    assert len(llm.calls_for("ops_select")) == 2
    assert "Error: invalid arguments" in llm.calls_for("ops_select")[1].last_user
    assert "APP-000002" in result.answer
    assert not result.escalated


async def test_ops_gives_up_after_max_steps(llm: FakeLLM, deps: AgentDeps) -> None:
    llm.add_rule(ANY, sel("get_application_status", {"application_id": "x"}), tag="ops_select")
    result = await ask(deps, "Статус заявки?")
    assert len(llm.calls_for("ops_select")) == 3
    assert result.answer == prompts.CLARIFY_ARGS[Language.RU]
    assert not result.escalated


async def test_incomplete_dangerous_request_still_goes_to_operator(
    llm: FakeLLM, deps: AgentDeps
) -> None:
    llm.add_rule(ANY, sel("create_payment", {"application_id": "APP-000001"}), tag="ops_select")
    result = await ask(deps, "Оплатите мою заявку APP-000001", participant_id="PRT-00001")
    assert result.escalation_reason is EscalationReason.APPROVAL_REQUIRED
    assert result.tool_calls[0].requires_approval
    # the operator sees the requested action (approve refuses it until args are complete)
    pending = sink(deps).items[0].pending_tool_calls
    assert [(c.name, c.args) for c in pending] == [
        ("create_payment", {"application_id": "APP-000001"})
    ]
    assert crm(deps).calls == []


async def test_ops_unavailable_tool_is_repaired(llm: FakeLLM, deps: AgentDeps) -> None:
    specs = [s for s in tool_specs() if s.name != "search_participant"]

    async def list_tools() -> list[ToolSpec]:
        return specs

    deps.crm.list_tools = list_tools  # type: ignore[method-assign]
    llm.add_rule(
        ANY,
        seq(sel("search_participant", {"query": "Ivan"}), sel("get_application_status", {})),
        tag="ops_select",
    )
    result = await ask(deps, "Статус заявки", participant_id="PRT-00002")
    assert "not available" in llm.calls_for("ops_select")[1].last_user
    assert result.tool_calls[0].name == "get_application_status"


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Уточните номер заявки, пожалуйста.", "Уточните номер заявки, пожалуйста."),
        ("Please tell me your application number.", None),
        ("", None),
    ],
)
async def test_ops_clarification_language(
    llm: FakeLLM, deps: AgentDeps, question: str, expected: str | None
) -> None:
    llm.add_rule(ANY, sel(None, clarification=question), tag="ops_select")
    result = await ask(deps, "Статус заявки", participant_id="PRT-00001")
    assert result.answer == (expected or prompts.CLARIFY_ARGS[Language.RU])
    assert result.tool_calls == []
    assert not result.escalated


async def test_hallucinated_participant_is_replaced(llm: FakeLLM, deps: AgentDeps) -> None:
    llm.add_rule(
        ANY, sel("get_application_status", {"participant_id": "PRT-00002"}), tag="ops_select"
    )
    result = await ask(deps, "Какой статус заявки?", participant_id="PRT-00001")
    assert result.tool_calls[0].args == {"participant_id": "PRT-00001"}
    assert "APP-000001" in result.answer


async def test_foreign_participant_is_denied(llm: FakeLLM, deps: AgentDeps) -> None:
    llm.add_rule(
        ANY, sel("get_application_status", {"participant_id": "PRT-00002"}), tag="ops_select"
    )
    result = await ask(
        deps, "Покажите статус заявки участника PRT-00002", participant_id="PRT-00001"
    )
    assert result.answer == prompts.ACCESS_DENIED[Language.RU]
    assert crm(deps).calls == []
    assert not result.escalated


async def test_policy_invalid_args_denial(llm: FakeLLM, deps: AgentDeps) -> None:
    class DenyAll:
        def check(self, call: ToolCall, *, context: dict[str, Any] | None = None) -> PolicyDecision:
            return PolicyDecision(action=PolicyAction.DENY, reason="invalid_args")

    deps.policy = DenyAll()
    result = await ask(deps, "Статус заявки APP-000001?")
    assert result.answer == prompts.CLARIFY_ARGS[Language.RU]


async def test_client_side_approval_guard(llm: FakeLLM, deps: AgentDeps) -> None:
    class AllowAll:
        def check(self, call: ToolCall, *, context: dict[str, Any] | None = None) -> PolicyDecision:
            return PolicyDecision(action=PolicyAction.ALLOW, reason="ok")

    deps.policy = AllowAll()
    result = await ask(deps, "Удалите заявку APP-000001", participant_id="PRT-00001")
    assert result.escalation_reason is EscalationReason.APPROVAL_REQUIRED
    assert result.tool_results[0].error_code == "approval_required"
    assert sink(deps).items[0].pending_tool_calls[0].name == "delete_application"


async def test_not_found_is_clarified(deps: AgentDeps) -> None:
    result = await ask(deps, "Статус заявки APP-000999?", participant_id="PRT-00001")
    assert result.answer == prompts.CLARIFY_NOT_FOUND[Language.RU]
    assert not result.escalated


@pytest.mark.parametrize("code", ["transport", "internal"])
async def test_tool_failure_escalates(deps: AgentDeps, code: str) -> None:
    crm(deps).fail = code
    result = await ask(deps, "Статус заявки APP-000001?", participant_id="PRT-00001")
    assert result.escalated
    assert result.escalation_reason is EscalationReason.TOOL_ERROR


async def test_tool_client_exception_is_transport(deps: AgentDeps) -> None:
    async def explode(call: ToolCall, **_: Any) -> ToolResult:
        raise ConnectionError("mcp down")

    deps.crm.call_tool = explode  # type: ignore[method-assign]
    result = await ask(deps, "Статус заявки APP-000001?", participant_id="PRT-00001")
    assert result.escalation_reason is EscalationReason.TOOL_ERROR
    assert result.tool_results[0].error_code == "transport"


async def test_list_tools_failure_escalates(deps: AgentDeps) -> None:
    async def explode() -> list[ToolSpec]:
        raise ConnectionError("mcp down")

    deps.crm.list_tools = explode  # type: ignore[method-assign]
    result = await ask(deps, "Статус заявки APP-000001?")
    assert result.escalation_reason is EscalationReason.TOOL_ERROR


async def test_ops_llm_failure_escalates(llm: FakeLLM, deps: AgentDeps) -> None:
    llm.add_rule(ANY, boom, tag="ops_select")
    result = await ask(deps, "Статус заявки APP-000001?")
    assert result.escalation_reason is EscalationReason.LOW_CONFIDENCE


async def test_ticket_args_are_completed(llm: FakeLLM, deps: AgentDeps) -> None:
    llm.add_rule(ANY, sel("create_ticket", {"subject": "", "category": None}), tag="ops_select")
    result = await ask(deps, "Не работает вход, создайте обращение")
    args = result.tool_calls[0].args
    assert args["subject"].startswith("Не работает")
    assert args["description"] and "category" not in args
    assert "TCK-" in result.answer


# --------------------------------------------------------------------------- escalation / guards


async def test_escalation_summary_failure_uses_dialog_tail(llm: FakeLLM, deps: AgentDeps) -> None:
    llm.add_rule(ANY, boom, tag="escalation_summary")
    result = await ask(deps, "Хочу поговорить с оператором")
    esc = sink(deps).items[0]
    assert result.escalated
    assert esc.summary.startswith("user: Хочу поговорить")
    assert esc.suggested_answer is None


async def test_escalation_sink_failure(deps: AgentDeps) -> None:
    async def explode(escalation: Any) -> str:
        raise RuntimeError("db down")

    deps.escalation_sink.submit = explode  # type: ignore[method-assign]
    result = await ask(deps, "Хочу поговорить с оператором")
    assert not result.escalated
    assert result.answer == prompts.ESCALATION_FAILED[Language.RU]


async def test_injection_detector_failure_does_not_block(deps: AgentDeps) -> None:
    class Broken:
        async def detect(self, text: str, *, lang: Language | None = None) -> InjectionVerdict:
            raise RuntimeError("classifier down")

    deps.injection_detector = Broken()
    result = await ask(deps, "Как стать резидентом технопарка?")
    assert not result.blocked
    assert result.citations


async def test_graph_crash_falls_back_to_escalation(deps: AgentDeps) -> None:
    service = ConversationService(deps)

    async def crash(state: Any) -> Any:
        raise RuntimeError("graph bug")

    service.graph.ainvoke = crash  # type: ignore[method-assign]
    result = await service.handle(IncomingMessage(conversation_id="c1", text="Привет, помогите"))
    assert result.escalated
    assert result.answer == prompts.ESCALATION_ACK[Language.RU]
    assert sink(deps).items[0].reason is EscalationReason.TOOL_ERROR

    async def explode(escalation: Any) -> str:
        raise RuntimeError("db down")

    deps.escalation_sink.submit = explode  # type: ignore[method-assign]
    result = await service.handle(IncomingMessage(conversation_id="c2", text="Hello there"))
    assert not result.escalated
    assert result.answer == prompts.ESCALATION_FAILED[Language.EN]


async def test_memory_and_handoff_outages_are_tolerated(deps: AgentDeps) -> None:
    class BrokenMemory:
        async def append(self, conversation_id: str, message: Message) -> None:
            raise ConnectionError("redis down")

        async def get_window(self, conversation_id: str, n: int | None = None) -> list[Message]:
            raise ConnectionError("redis down")

        async def get_summary(self, conversation_id: str) -> str | None:
            raise ConnectionError("redis down")

        async def set_summary(self, conversation_id: str, summary: str) -> None:
            raise ConnectionError("redis down")

        async def count(self, conversation_id: str) -> int:
            raise ConnectionError("redis down")

        async def clear(self, conversation_id: str) -> None:
            raise ConnectionError("redis down")

    class BrokenSummarizer:
        async def maybe_summarize(self, conversation_id: str) -> str | None:
            raise ConnectionError("redis down")

    async def no_handoff(conversation_id: str) -> str | None:
        raise ConnectionError("db down")

    deps.memory = BrokenMemory()
    deps.summarizer = BrokenSummarizer()
    deps.escalation_sink.active_handoff = no_handoff  # type: ignore[method-assign]
    result = await ask(deps, "Как стать резидентом технопарка?")
    assert result.citations and not result.escalated


async def test_guard_out_empty_answer_escalates(deps: AgentDeps) -> None:
    nodes = AgentNodes(deps)
    state: ConversationState = {"answer": "  ", "intent_confidence": 0.9}
    update = await nodes.guard_out(state)
    assert update["needs_escalation"]
    assert update["escalation_reason"] is EscalationReason.LOW_CONFIDENCE


def test_context_messages_limits_and_filters() -> None:
    history = [
        Message(role=Role.USER, content="a"),
        Message(role=Role.USER, content="bad", name="blocked"),
        Message(role=Role.TOOL, content="tool", name="x"),
        Message(role=Role.ASSISTANT, content="b"),
    ]
    state: ConversationState = {"history": history, "summary": "s"}
    msgs = context_messages(state)
    assert [m["content"] for m in msgs] == ["Conversation summary: s", "a", "b"]
    assert context_messages(state, limit=1)[-1]["content"] == "b"
    assert len(context_messages(state, limit=0)) == 1


def test_simple_masker_spans() -> None:
    masker = SimplePIIMasker()
    text = "ИИН 900101400013, тел 8 (701) 123-45-67, карта 4111 1111 1111 1111"
    masked = masker.mask(text)
    assert masked == "ИИН [IIN], тел [PHONE], карта [CARD]"
    assert [m.kind.value for m in masker.find(text)] == ["iin", "phone", "card"]


async def test_ops_drops_ids_the_user_never_wrote(llm: FakeLLM, deps: AgentDeps) -> None:
    # small models copy sample ids from tool descriptions; identity must win instead
    llm.add_rule(
        ANY, sel("get_application_status", {"application_id": "APP-000123"}), tag="ops_select"
    )
    result = await ask(deps, "Какой статус моей заявки?", participant_id="PRT-00001")
    assert result.tool_calls[0].args == {"participant_id": "PRT-00001"}


async def test_ticket_request_is_opened_even_if_model_asks_back(
    llm: FakeLLM, deps: AgentDeps
) -> None:
    llm.add_rule(ANY, sel(None, clarification="Какой номер?", confidence=0.5), tag="ops_select")
    text = "Не могу войти в кабинет, откройте обращение"
    result = await ask(deps, text, participant_id="PRT-00001")
    assert [c.name for c in result.tool_calls] == ["create_ticket"]


async def test_placeholder_only_search_becomes_own_status_lookup(
    llm: FakeLLM, deps: AgentDeps
) -> None:
    llm.add_rule(ANY, sel("search_participant", {"query": "ИИН [IIN]"}), tag="ops_select")
    result = await ask(deps, "ИИН [IIN], какой статус моей заявки?", participant_id="PRT-00001")
    assert result.tool_calls[0].name == "get_application_status"
    assert result.tool_calls[0].args == {"participant_id": "PRT-00001"}


async def test_list_free_slots_with_exact_date_and_time_books(
    llm: FakeLLM, deps: AgentDeps
) -> None:
    llm.add_rule(ANY, sel("list_free_slots", {}), tag="ops_select")
    result = await ask(deps, "Запишите меня на 2027-01-12 в 10:00", participant_id="PRT-00001")
    assert result.tool_calls[0].name == "book_slot"
    assert result.tool_calls[0].args["date"] == "2027-01-12"


async def test_general_howto_goes_to_faq_not_ops(llm: FakeLLM, deps: AgentDeps) -> None:
    llm.add_rule(
        ANY, {"intent": "payment_status", "language": "ru", "confidence": 0.9}, tag="router"
    )
    result = await ask(deps, "Как оплатить членский взнос картой?")
    assert result.intent is Intent.FAQ and not result.tool_calls
