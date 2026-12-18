"""LangGraph node implementations (guard_in, router, workers, escalation, guard_out).

Every node takes the ConversationState and returns a partial update. Nodes never raise for
LLM/tool failures: they degrade to an escalation and record the error in ``errors``.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Sequence
from typing import Any

from opentelemetry import trace
from pydantic import ValidationError

from agentops.agents import prompts
from agentops.agents.deps import AgentDeps
from agentops.agents.keywords import (
    APP_ID,
    HHMM,
    ISO_DATE,
    PAY_ID,
    SLOT_ID,
    is_howto,
    keyword_intent,
    last_match,
    parse_amount,
    strong_intent,
    wants_booking,
)
from agentops.agents.render import render_tool_result
from agentops.agents.schemas import EscalationSummary, FaqAnswer, RouterDecision, ToolSelection
from agentops.core.domain import APPLICATION_ID_RE, PAYMENT_ID_RE, SLOT_ID_RE
from agentops.core.errors import LLMError
from agentops.core.lang import detect_language
from agentops.core.logging import get_logger
from agentops.core.telemetry import ATTR_TOOL_REQUIRES_APPROVAL, current_trace_id
from agentops.core.tools import (
    IDENTITY_ARG_TOOLS,
    TOOL_ARGS,
    ToolErrorCode,
    ToolName,
    is_dangerous,
)
from agentops.core.types import (
    INTENT_ROUTE,
    AgentDecision,
    Channel,
    ConversationState,
    Escalation,
    EscalationReason,
    Intent,
    Language,
    PolicyAction,
    RetrievedChunk,
    Role,
    Route,
    ToolCall,
    ToolCaller,
    ToolResult,
    ToolSpec,
)
from agentops.memory.summarizer import BLOCKED_MARK

log = get_logger(__name__)

OPS_CONTEXT_PREFIX = "Context:"
OPS_MAX_STEPS = 3  # select -> validate -> repair iterations before asking the user
FAQ_CONTEXT_MESSAGES = 4
PRIOR_AGREE_CONFIDENCE = 0.85  # LLM and keyword prior agree -> trust at least this much
PRIOR_FALLBACK_CONFIDENCE = 0.65  # unsure LLM disagrees with the prior -> take the prior
LLM_UNSURE = 0.5
STRONG_PRIOR_CONFIDENCE = 0.8  # record id / "my application" overrides an faq/irrelevant guess
CLARIFY_CONFIDENCE = 0.8  # a clarifying question / business error is a valid, final answer
TOOL_OK_CONFIDENCE = 0.9
UNGROUNDED_CAP = 0.5  # FAQ answer not supported by the cited text -> escalate
_WORD = re.compile(r"[^\W\d_]{4,}", re.UNICODE)

# well-formed record ids the model may only copy from the dialog, never make up
_ID_ARGS: dict[str, re.Pattern[str]] = {
    "application_id": re.compile(APPLICATION_ID_RE),
    "payment_id": re.compile(PAYMENT_ID_RE),
    "slot_id": re.compile(SLOT_ID_RE),
}

# lookup keys that make participant_id redundant (args models require exactly one key)
_SPECIFIC_KEYS: dict[str, tuple[str, ...]] = {
    ToolName.GET_APPLICATION_STATUS.value: ("application_id",),
    ToolName.CHECK_PAYMENT_STATUS.value: ("payment_id", "application_id"),
}


def _err(state: ConversationState, msg: str) -> list[str]:
    return [*state.get("errors", []), msg]


def context_messages(state: ConversationState, *, limit: int | None = None) -> list[dict[str, str]]:
    """Summary (system) + memory window as chat messages; blocked inputs are skipped."""
    out: list[dict[str, str]] = []
    summary = state.get("summary")
    if summary:
        out.append({"role": "system", "content": f"Conversation summary: {summary}"})
    history = [
        m
        for m in state.get("history", [])
        if m.role in (Role.USER, Role.ASSISTANT) and m.name != BLOCKED_MARK
    ]
    if limit is not None:
        history = history[-limit:] if limit > 0 else []
    out.extend({"role": m.role.value, "content": m.content} for m in history)
    return out


def _dialog_texts(state: ConversationState) -> list[str]:
    """Masked dialog text (oldest first) used to check that ids were really mentioned."""
    texts = [state.get("summary") or ""]
    texts += [m.content for m in state.get("history", []) if m.name != BLOCKED_MARK]
    texts.append(state.get("masked_text", ""))
    return texts


_APP_ID_TOOLS = (
    ToolName.GET_APPLICATION_STATUS,
    ToolName.CREATE_PAYMENT,
    ToolName.DELETE_APPLICATION,
)


def _user_texts(state: ConversationState) -> list[str]:
    """Masked user messages only (oldest first): dates/amounts are taken from the user."""
    texts = [
        m.content
        for m in state.get("history", [])
        if m.role is Role.USER and m.name != BLOCKED_MARK
    ]
    texts.append(state.get("masked_text", ""))
    return texts


def _newest_payment_key(texts: Sequence[str]) -> tuple[str, str] | None:
    """Newest PAY-/APP- id in the dialog as a check_payment_status lookup key."""
    for text in reversed(texts):
        pay, app = last_match(PAY_ID, [text]), last_match(APP_ID, [text])
        if pay:
            return "payment_id", pay
        if app:
            return "application_id", app
    return None


_PLACEHOLDER = re.compile(r"\[[A-Z_]+\]")
_PII_LABELS = re.compile(r"\b(iin|иин|жсн|phone|телефон|номер|nomer|email|e-mail|почта)\b", re.I)


def _searchable(query: str) -> bool:
    """False for queries made only of PII placeholders / labels ("IIN [IIN]")."""
    rest = _PII_LABELS.sub("", _PLACEHOLDER.sub("", query))
    return len(re.sub(r"\W", "", rest)) >= 2


def ground_args(state: ConversationState, tool: ToolName, args: dict[str, Any]) -> None:
    """Fill ids, dates and amounts the model left out but the dialog states (newest wins).

    The LLM chooses the tool; values the user typed are copied, never guessed, so a small
    model that drops or mangles an id does not change which record is touched.
    """
    texts = _dialog_texts(state)
    users = _user_texts(state)
    if tool in _APP_ID_TOOLS and "application_id" not in args:
        app = last_match(APP_ID, texts)
        if app:
            args["application_id"] = app
    if tool is ToolName.CHECK_PAYMENT_STATUS and not (
        "payment_id" in args or "application_id" in args
    ):
        found = _newest_payment_key(texts)
        if found:
            args[found[0]] = found[1]
    if tool is ToolName.CREATE_PAYMENT and "amount_kzt" not in args:
        amount = parse_amount(users)
        if amount:
            args["amount_kzt"] = amount
    if tool is ToolName.BOOK_SLOT:
        current = last_match(SLOT_ID, users[-1:])
        if current and args.get("slot_id") != current:
            # the slot the user just named beats any date the model filled in
            args["slot_id"] = current
            args.pop("date", None)
            args.pop("time", None)
    if tool is ToolName.BOOK_SLOT and not args.get("slot_id") and not args.get("date"):
        slot = last_match(SLOT_ID, users)
        if slot:
            args["slot_id"] = slot
            return
        for text in reversed(users):
            date = last_match(ISO_DATE, [text])
            if date:
                args["date"] = date
                hm = HHMM.search(text)
                if hm and "time" not in args:
                    args["time"] = hm.group(0)
                return


def _lang(state: ConversationState) -> Language:
    return state.get("language", Language.RU)


def _format_tools(specs: Sequence[ToolSpec]) -> str:
    lines = []
    for spec in specs:
        props: dict[str, Any] = spec.input_schema.get("properties", {})
        required = set(spec.input_schema.get("required", []))
        params = []
        for pname, pschema in props.items():
            ptype = pschema.get("format") or pschema.get("type")
            if ptype is None and "anyOf" in pschema:
                kinds = [a.get("format") or a.get("type") for a in pschema["anyOf"]]
                ptype = "|".join(k for k in kinds if k and k != "null")
            mark = "" if pname in required else "?"
            params.append(f"{pname}{mark}: {ptype or 'any'}")
        danger = " [needs operator approval]" if spec.dangerous else ""
        desc = spec.description.replace("[DANGEROUS - requires operator approval]", "").strip()
        lines.append(f"- {spec.name}({', '.join(params)}): {desc}{danger}")
    return "\n".join(lines)


def _grounding(answer: str, sources: Sequence[str]) -> float | None:
    """Share of answer words (5-char stems) found in the sources; None if too short to judge."""
    words = {w.lower()[:5] for w in _WORD.findall(answer)}
    if len(words) < 3:
        return None
    corpus = " ".join(sources).lower()
    return sum(w in corpus for w in words) / len(words)


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
EXTRACTIVE_SENTENCES = 2
EXTRACTIVE_CONFIDENCE = 0.7  # verbatim KB text in the user's language: safe, if less tailored


def _extractive_answer(
    out: FaqAnswer, chunks: Sequence[RetrievedChunk], lang: Language
) -> FaqAnswer | None:
    """First sentences of the best same-language article the model cited (else retrieved)."""
    cited = set(out.cited_article_ids)
    same = [c for c in chunks if c.lang is lang]
    best = next((c for c in same if c.article_id in cited), same[0] if same else None)
    if best is None:
        return None
    text = " ".join(_SENTENCE_END.split(best.text.strip())[:EXTRACTIVE_SENTENCES])
    return FaqAnswer(
        answer=text, cited_article_ids=[best.article_id], confidence=EXTRACTIVE_CONFIDENCE
    )


class AgentNodes:
    """Graph nodes bound to their dependencies (DI via AgentDeps)."""

    def __init__(self, deps: AgentDeps) -> None:
        self.deps = deps
        self.settings = deps.settings
        self._tool_specs: list[ToolSpec] | None = None

    # ------------------------------------------------------------------ guard_in

    async def guard_in(self, state: ConversationState) -> dict[str, Any]:
        text = state.get("user_text", "")
        masked = self.deps.masker.mask(text)
        lang, conf = detect_language(text)
        threshold = self.settings.language_llm_threshold
        if conf < threshold:
            hinted = state.get("language")
            if hinted is not None:
                # channel hint (e.g. Telegram UI language) beats a weak guess
                lang, conf = hinted, threshold
            else:
                users = [m.content for m in state.get("history", []) if m.role is Role.USER]
                if users:
                    h_lang, h_conf = detect_language(" ".join(users[-3:]))
                    if h_conf >= threshold:
                        lang, conf = h_lang, threshold
        update: dict[str, Any] = {
            "masked_text": masked,
            "language": lang,
            "language_confidence": conf,
            "blocked": False,
            "errors": list(state.get("errors", [])),
        }
        try:
            verdict = await self.deps.injection_detector.detect(masked, lang=lang)
        except Exception as exc:  # detector failure must not take the turn down
            log.warning("injection_detector_failed", error=str(exc)[:200])
            update["errors"] = _err(state, f"injection_detector: {exc}")
            update["injection"] = None
            return update
        update["injection"] = verdict
        if verdict.is_injection:
            update.update(
                blocked=True,
                answer=prompts.BLOCKED_MESSAGE[lang],
                confidence=1.0,
                citations=[],
                escalated=False,
            )
            log.info("input_blocked", score=verdict.score, reasons=verdict.reasons)
        return update

    # ------------------------------------------------------------------ router

    async def router(self, state: ConversationState) -> dict[str, Any]:
        masked = state.get("masked_text", "")
        prior = keyword_intent(masked)
        hint = prior.value if prior is not None else "none"
        messages = [
            {"role": "system", "content": prompts.ROUTER_SYSTEM},
            *context_messages(state),
            {"role": "system", "content": f"Keyword hint: {hint}"},
            {"role": "user", "content": masked},
        ]
        lang = _lang(state)
        try:
            decision, _ = await self.deps.llm.chat_structured(
                messages, RouterDecision, tag="router"
            )
        except LLMError as exc:
            log.warning("router_failed", error=str(exc)[:200])
            return {
                "intent": Intent.FAQ,
                "intent_confidence": 0.0,
                "route": Route.FAQ_AGENT,
                "language": lang,
                "errors": _err(state, f"router: {exc}"),
            }
        intent, conf = decision.intent, decision.confidence
        if prior is not None:
            if prior is intent:
                conf = max(conf, PRIOR_AGREE_CONFIDENCE)
            elif conf < LLM_UNSURE or (
                intent is Intent.IRRELEVANT and prior is not Intent.IRRELEVANT
            ):
                # a domain keyword means the message is in scope: never refuse it
                intent, conf = prior, PRIOR_FALLBACK_CONFIDENCE
        recent = " ".join(m["content"] for m in context_messages(state, limit=4))
        strong = strong_intent(masked, recent)
        if strong is not None and intent in (Intent.FAQ, Intent.IRRELEVANT):
            # small models answer "my application" / "APP-..." as FAQ; ids are hard evidence
            intent, conf = strong, STRONG_PRIOR_CONFIDENCE
        elif strong is None and INTENT_ROUTE[intent] is Route.OPS_AGENT and is_howto(masked):
            # "how do I pay / reschedule?" names no record: it is a KB question
            intent, conf = Intent.FAQ, PRIOR_FALLBACK_CONFIDENCE
        if state.get("language_confidence", 0.0) < self.settings.language_llm_threshold:
            lang = decision.language
        return {
            "intent": intent,
            "intent_confidence": conf,
            "route": INTENT_ROUTE[intent],
            "language": lang,
        }

    # ------------------------------------------------------------------ faq_agent

    async def faq_agent(self, state: ConversationState) -> dict[str, Any]:
        lang = _lang(state)
        masked = state.get("masked_text", "")
        try:
            chunks = await self.deps.retriever.search(masked, lang=lang, k=self.settings.rag_top_k)
        except Exception as exc:  # retriever is local, but never crash the turn
            log.warning("retriever_failed", error=str(exc)[:200])
            return self._faq_no_answer(state, [], error=f"retriever: {exc}")
        if not chunks or chunks[0].relevance < self.settings.rag_min_relevance:
            return self._faq_no_answer(state, chunks)

        articles = "\n\n".join(f"[{c.article_id}] {c.title}\n{c.text}" for c in chunks)
        messages = [
            {
                "role": "system",
                "content": prompts.FAQ_SYSTEM.format(language=prompts.LANGUAGE_NAMES[lang]),
            },
            {"role": "system", "content": f"Knowledge base articles:\n\n{articles}"},
            *context_messages(state, limit=FAQ_CONTEXT_MESSAGES),
            {"role": "user", "content": masked},
        ]
        try:
            out, _ = await self.deps.llm.chat_structured(messages, FaqAnswer, tag="faq_answer")
            out = await self._ensure_language(out, messages, lang, chunks)
        except LLMError as exc:
            log.warning("faq_llm_failed", error=str(exc)[:200])
            decision = AgentDecision(
                answer=prompts.CLARIFY_FAQ[lang],
                confidence=0.0,
                needs_escalation=True,
                escalation_reason=EscalationReason.LOW_CONFIDENCE,
            )
            return self._worker_update(decision, retrieved=chunks, errors=_err(state, str(exc)))

        by_id = {c.article_id: c for c in chunks}
        cited = [by_id[a] for a in dict.fromkeys(out.cited_article_ids) if a in by_id]
        confidence = out.confidence
        if not cited:
            # model cited nothing retrievable: keep a pointer but don't trust it fully
            cited, confidence = [chunks[0]], min(confidence, UNGROUNDED_CAP)
        support = _grounding(out.answer, [f"{c.title} {c.text}" for c in cited])
        if support is not None and support < 0.25:
            confidence = min(confidence, UNGROUNDED_CAP)
        if not out.answer.strip():
            confidence = 0.0
        decision = AgentDecision(
            answer=out.answer.strip() or prompts.CLARIFY_FAQ[lang],
            confidence=confidence,
            citations=[c.to_citation() for c in cited],
        )
        return self._worker_update(decision, retrieved=chunks)

    async def _ensure_language(
        self,
        out: FaqAnswer,
        messages: list[dict[str, str]],
        lang: Language,
        chunks: Sequence[RetrievedChunk],
    ) -> FaqAnswer:
        """Small models drift to Russian/English; re-ask once, then quote the article."""
        detected, conf = detect_language(out.answer, default=lang)
        if detected is lang or conf < 0.8:
            return out
        retry = [
            *messages,
            {"role": "assistant", "content": out.model_dump_json()},
            {
                "role": "user",
                "content": (
                    f"Rewrite the answer in {prompts.LANGUAGE_NAMES[lang]} only. Same JSON format."
                ),
            },
        ]
        again, _ = await self.deps.llm.chat_structured(retry, FaqAnswer, tag="faq_answer")
        detected, conf = detect_language(again.answer, default=lang)
        if detected is not lang and conf >= 0.8:
            return _extractive_answer(again, chunks, lang) or again.model_copy(
                update={"confidence": min(again.confidence, UNGROUNDED_CAP)}
            )
        return again

    def _faq_no_answer(
        self, state: ConversationState, chunks: list[RetrievedChunk], *, error: str | None = None
    ) -> dict[str, Any]:
        decision = AgentDecision(
            answer=prompts.CLARIFY_FAQ[_lang(state)],
            confidence=0.0,
            needs_escalation=True,
            escalation_reason=EscalationReason.NO_ANSWER,
        )
        errors = _err(state, error) if error else list(state.get("errors", []))
        return self._worker_update(decision, retrieved=chunks, errors=errors)

    # ------------------------------------------------------------------ ops_agent

    async def _specs(self) -> list[ToolSpec]:
        if self._tool_specs is None:
            known = {t.value for t in ToolName}
            specs = await self.deps.crm.list_tools()
            self._tool_specs = [s for s in specs if s.name in known]
        return self._tool_specs

    def _prepare_args(
        self, state: ConversationState, name: str, raw: dict[str, Any]
    ) -> tuple[str, dict[str, Any]]:
        """Normalise LLM args: drop junk/hallucinated identity, fill identity from the channel."""
        masked = state.get("masked_text", "")
        if name == ToolName.LIST_FREE_SLOTS and wants_booking(masked):
            name, raw = ToolName.BOOK_SLOT.value, {}  # "book me on <date> <time>" is a booking
        if name == ToolName.SEARCH_PARTICIPANT and not _searchable(str(raw.get("query", ""))):
            # a query of masked placeholders finds nothing: look up the user's own records
            pay = state.get("intent") is Intent.PAYMENT_STATUS
            name = (ToolName.CHECK_PAYMENT_STATUS if pay else ToolName.GET_APPLICATION_STATUS).value
            raw = {}
        tool = ToolName(name)
        fields = TOOL_ARGS[tool].model_fields
        args = {
            k: (v.strip() if isinstance(v, str) else v)
            for k, v in raw.items()
            if k in fields and v is not None and v != ""
        }
        me = state.get("participant_id")
        dialog = " ".join(_dialog_texts(state)).upper()
        for key, pattern in _ID_ARGS.items():
            value = str(args.get(key, ""))
            if pattern.fullmatch(value) and value.upper() not in dialog:
                args.pop(key)  # invented (often a sample id); malformed ones go to repair
        given = args.get("participant_id")
        if given is not None and given != me and str(given).upper() not in dialog:
            args.pop("participant_id")  # invented by the model, not said by the user
        ground_args(state, tool, args)
        specific = _SPECIFIC_KEYS.get(name, ())
        if any(k in args for k in specific) and args.get("participant_id") == me:
            args.pop("participant_id", None)
        if (
            tool in IDENTITY_ARG_TOOLS
            and me
            and "participant_id" not in args
            and not any(k in args for k in specific)
        ):
            args["participant_id"] = me
        if tool is ToolName.BOOK_SLOT and not args.get("slot_id") and not args.get("date"):
            # no concrete slot/date: offer free slots instead of failing validation
            return ToolName.LIST_FREE_SLOTS.value, {}
        if tool is ToolName.CREATE_TICKET:
            masked = state.get("masked_text", "")
            if len(str(args.get("subject", ""))) < 3:
                args["subject"] = (masked[:80] or "Support request").ljust(3, ".")
            if len(str(args.get("description", ""))) < 3:
                args["description"] = masked.ljust(3, ".")
            args.setdefault("conversation_id", state.get("conversation_id"))
        return name, args

    @staticmethod
    def _needs_login(name: str, args: dict[str, Any]) -> bool:
        if name == ToolName.BOOK_SLOT:
            return "participant_id" not in args
        keys = _SPECIFIC_KEYS.get(name)
        if keys is None:
            return False
        return "participant_id" not in args and not any(k in args for k in keys)

    async def ops_agent(self, state: ConversationState) -> dict[str, Any]:
        lang = _lang(state)
        try:
            specs = await self._specs()
        except Exception as exc:
            log.warning("list_tools_failed", error=str(exc)[:200])
            return self._ops_escalate(state, EscalationReason.TOOL_ERROR, f"list_tools: {exc}")

        today = dt.datetime.now(dt.UTC).date().isoformat()
        intent = state.get("intent")
        ctx = (
            f"{OPS_CONTEXT_PREFIX} intent={intent.value if intent else 'unknown'}; "
            f"participant={'logged in' if state.get('participant_id') else 'anonymous'}; "
            f"today={today}; reply_language={lang.value}"
        )
        base = [
            {
                "role": "system",
                "content": prompts.OPS_SYSTEM.format(
                    language=prompts.LANGUAGE_NAMES[lang], tools=_format_tools(specs)
                ),
            },
            {"role": "system", "content": ctx},
            *context_messages(state),
            {"role": "user", "content": state.get("masked_text", "")},
        ]
        available = {s.name for s in specs}
        repair: list[dict[str, str]] = []
        last_invalid: ToolCall | None = None

        for _step in range(OPS_MAX_STEPS):
            try:
                sel, _ = await self.deps.llm.chat_structured(
                    [*base, *repair], ToolSelection, tag="ops_select"
                )
            except LLMError as exc:
                log.warning("ops_select_failed", error=str(exc)[:200])
                return self._ops_escalate(state, EscalationReason.LOW_CONFIDENCE, str(exc))

            if (
                sel.tool is None
                and intent is Intent.CREATE_TICKET
                and ToolName.CREATE_TICKET.value in available
            ):
                # an explicit "open a ticket" needs no clarification: the message is the ticket
                sel = sel.model_copy(update={"tool": ToolName.CREATE_TICKET, "args": {}})
            if sel.tool is None:
                return self._ops_clarify(state, sel)
            if sel.tool.value not in available:
                repair = self._repair(sel, f"tool {sel.tool.value} is not available")
                continue

            name, args = self._prepare_args(state, sel.tool.value, sel.args)
            if self._needs_login(name, args):
                return self._worker_update(
                    AgentDecision(answer=prompts.CLARIFY_LOGIN[lang], confidence=CLARIFY_CONFIDENCE)
                )
            try:
                TOOL_ARGS[ToolName(name)].model_validate(args)
            except ValidationError as exc:
                last_invalid = ToolCall(name=name, args=args)
                errors = "; ".join(
                    f"{'.'.join(str(p) for p in e['loc']) or 'args'}: {e['msg']}"
                    for e in exc.errors()
                )
                repair = self._repair(sel, f"invalid arguments for {name}: {errors}")
                continue
            return await self._run_tool(state, ToolCall(name=name, args=args), sel.confidence)

        if last_invalid is not None and is_dangerous(last_invalid.name):
            # the user asked for a dangerous action; an operator must see it even if incomplete
            call = last_invalid.model_copy(update={"requires_approval": True})
            decision = AgentDecision(
                answer=prompts.APPROVAL_PENDING[lang],
                confidence=CLARIFY_CONFIDENCE,
                tool_calls=[call],
                needs_escalation=True,
                escalation_reason=EscalationReason.APPROVAL_REQUIRED,
            )
            # the panel shows it but refuses to execute until the args are complete
            return self._worker_update(decision, pending=[call])
        return self._worker_update(
            AgentDecision(answer=prompts.CLARIFY_ARGS[lang], confidence=CLARIFY_CONFIDENCE)
        )

    @staticmethod
    def _repair(sel: ToolSelection, problem: str) -> list[dict[str, str]]:
        return [
            {"role": "assistant", "content": sel.model_dump_json()},
            {"role": "user", "content": f"Error: {problem}. Reply again with corrected JSON."},
        ]

    def _ops_clarify(self, state: ConversationState, sel: ToolSelection) -> dict[str, Any]:
        lang = _lang(state)
        question = (sel.clarification or "").strip()
        detected, conf = detect_language(question, default=lang)
        if not question or (detected is not lang and conf >= 0.8):
            question = prompts.CLARIFY_ARGS[lang]  # never answer in the wrong language
        return self._worker_update(
            AgentDecision(answer=self.deps.masker.mask(question), confidence=CLARIFY_CONFIDENCE)
        )

    def _ops_escalate(
        self, state: ConversationState, reason: EscalationReason, error: str
    ) -> dict[str, Any]:
        decision = AgentDecision(
            answer=prompts.ESCALATION_ACK[_lang(state)],
            confidence=0.0,
            needs_escalation=True,
            escalation_reason=reason,
        )
        return self._worker_update(decision, errors=_err(state, error))

    async def _run_tool(
        self, state: ConversationState, call: ToolCall, selection_conf: float
    ) -> dict[str, Any]:
        lang = _lang(state)
        context = {
            "participant_id": state.get("participant_id"),
            "conversation_id": state.get("conversation_id"),
        }
        policy = self.deps.policy.check(call, context=context)
        span = trace.get_current_span()
        if policy.action is PolicyAction.REQUIRE_APPROVAL:
            pending = call.model_copy(update={"requires_approval": True})
            span.set_attribute(ATTR_TOOL_REQUIRES_APPROVAL, True)
            log.info("tool_requires_approval", tool=call.name, reason=policy.reason)
            decision = AgentDecision(
                answer=prompts.APPROVAL_PENDING[lang],
                confidence=TOOL_OK_CONFIDENCE,
                tool_calls=[pending],
                needs_escalation=True,
                escalation_reason=EscalationReason.APPROVAL_REQUIRED,
            )
            return self._worker_update(decision, pending=[pending])
        if policy.action is PolicyAction.DENY:
            log.info("tool_denied", tool=call.name, reason=policy.reason)
            answer = {
                "identity_mismatch": prompts.ACCESS_DENIED[lang],
                "login_required": prompts.CLARIFY_LOGIN[lang],
            }.get(policy.reason, prompts.CLARIFY_ARGS[lang])
            return self._worker_update(
                AgentDecision(answer=answer, confidence=CLARIFY_CONFIDENCE, tool_calls=[call])
            )

        try:
            # crm-mcp scopes the call to this end user (own records only)
            caller = ToolCaller(participant_id=state.get("participant_id"))
            result = await self.deps.crm.call_tool(call, caller=caller)
        except Exception as exc:  # client should not raise; treat as transport failure
            result = ToolResult(
                call_id=call.id,
                name=call.name,
                ok=False,
                error=str(exc)[:200],
                error_code=ToolErrorCode.TRANSPORT.value,
            )
        if result.ok:
            decision = AgentDecision(
                answer=render_tool_result(result, lang),
                confidence=max(selection_conf, TOOL_OK_CONFIDENCE),
                tool_calls=[call],
                tool_results=[result],
            )
            return self._worker_update(decision)
        if result.error_code == ToolErrorCode.APPROVAL_REQUIRED:
            # client-side defence in depth caught a dangerous call the policy let through
            pending = call.model_copy(update={"requires_approval": True})
            decision = AgentDecision(
                answer=prompts.APPROVAL_PENDING[lang],
                confidence=TOOL_OK_CONFIDENCE,
                tool_calls=[pending],
                tool_results=[result],
                needs_escalation=True,
                escalation_reason=EscalationReason.APPROVAL_REQUIRED,
            )
            return self._worker_update(decision, pending=[pending])
        business = {
            ToolErrorCode.NOT_FOUND.value,
            ToolErrorCode.INVALID_ARGS.value,
            ToolErrorCode.CONFLICT.value,
            ToolErrorCode.DENIED.value,
            ToolErrorCode.UNKNOWN_TOOL.value,
        }
        if result.error_code in business:
            decision = AgentDecision(
                answer=render_tool_result(result, lang),
                confidence=CLARIFY_CONFIDENCE,
                tool_calls=[call],
                tool_results=[result],
            )
            return self._worker_update(decision)
        decision = AgentDecision(
            answer=prompts.ESCALATION_ACK[lang],
            confidence=0.0,
            tool_calls=[call],
            tool_results=[result],
            needs_escalation=True,
            escalation_reason=EscalationReason.TOOL_ERROR,
        )
        return self._worker_update(
            decision, errors=_err(state, f"tool {call.name}: {result.error_code} {result.error}")
        )

    # ------------------------------------------------------------------ refuse

    async def refuse(self, state: ConversationState) -> dict[str, Any]:
        return self._worker_update(
            AgentDecision(answer=prompts.REFUSAL_MESSAGE[_lang(state)], confidence=1.0)
        )

    # ------------------------------------------------------------------ guard_out

    async def guard_out(self, state: ConversationState) -> dict[str, Any]:
        decision = state.get("decision")
        worker_conf = decision.confidence if decision is not None else 0.0
        confidence = min(state.get("intent_confidence", 0.0), worker_conf)
        answer = state.get("answer", "")
        masked_answer = self.deps.masker.mask(answer)
        if masked_answer != answer:
            log.warning("answer_pii_masked")
        needs = bool(state.get("needs_escalation"))
        reason = state.get("escalation_reason")
        if not masked_answer.strip():
            needs, reason = True, reason or EscalationReason.LOW_CONFIDENCE
        if confidence < self.settings.escalation_confidence_threshold:
            needs = True
            reason = reason or EscalationReason.LOW_CONFIDENCE
        return {
            "answer": masked_answer,
            "confidence": confidence,
            "needs_escalation": needs,
            "escalation_reason": reason if needs else None,
        }

    # ------------------------------------------------------------------ escalation

    async def escalation(self, state: ConversationState) -> dict[str, Any]:
        lang = _lang(state)
        intent = state.get("intent")
        if state.get("route") is Route.ESCALATION and intent is Intent.COMPLAINT:
            reason = EscalationReason.COMPLAINT
        elif state.get("route") is Route.ESCALATION and intent is Intent.HUMAN_REQUEST:
            reason = EscalationReason.HUMAN_REQUEST
        else:
            reason = state.get("escalation_reason") or EscalationReason.LOW_CONFIDENCE

        messages = [
            {
                "role": "system",
                "content": prompts.ESCALATION_SYSTEM.format(
                    language=prompts.LANGUAGE_NAMES[lang], reason=reason.value
                ),
            },
            *context_messages(state),
            {"role": "user", "content": state.get("masked_text", "")},
        ]
        errors = list(state.get("errors", []))
        mask = self.deps.masker.mask
        try:
            note, _ = await self.deps.llm.chat_structured(
                messages, EscalationSummary, tag="escalation_summary"
            )
            summary = mask(note.summary.strip())
            suggested = mask(note.suggested_answer.strip()) if note.suggested_answer else None
        except LLMError as exc:
            errors.append(f"escalation_summary: {exc}")
            last = [
                *context_messages(state)[-2:],
                {"role": "user", "content": state.get("masked_text", "")},
            ]
            summary = "\n".join(f"{m['role']}: {m['content']}" for m in last)
            suggested = None
        if not summary:
            summary = state.get("masked_text", "")
        draft = state.get("answer", "")
        if suggested is None and reason is EscalationReason.LOW_CONFIDENCE and draft:
            suggested = draft  # the unsure worker answer is the best draft we have

        confidence = state.get("confidence", state.get("intent_confidence", 0.0))
        pending = list(state.get("pending_tool_calls", []))
        escalation = Escalation(
            conversation_id=state.get("conversation_id", ""),
            channel=state.get("channel", Channel.API),
            participant_id=state.get("participant_id"),
            reason=reason,
            language=lang,
            intent=intent,
            summary=summary,
            suggested_answer=suggested,
            user_message=state.get("masked_text", ""),
            pending_tool_calls=pending,
            confidence=confidence,
            trace_id=current_trace_id(),
        )
        ack = (
            prompts.APPROVAL_PENDING[lang]
            if reason is EscalationReason.APPROVAL_REQUIRED
            else prompts.ESCALATION_ACK[lang]
        )
        try:
            escalation_id = await self.deps.escalation_sink.submit(escalation)
        except Exception as exc:
            log.error("escalation_submit_failed", error=str(exc)[:200])
            errors.append(f"escalation_submit: {exc}")
            return {
                "answer": prompts.ESCALATION_FAILED[lang],
                "escalated": False,
                "escalation": None,
                "escalation_reason": reason,
                "confidence": confidence,
                "errors": errors,
            }
        escalation = escalation.model_copy(update={"id": escalation_id})
        log.info("escalated", escalation_id=escalation_id, reason=reason.value)
        return {
            "answer": ack,
            "escalated": True,
            "escalation": escalation,
            "escalation_reason": reason,
            "needs_escalation": True,
            "confidence": confidence,
            "errors": errors,
        }

    # ------------------------------------------------------------------ helpers

    def _worker_update(
        self,
        decision: AgentDecision,
        *,
        retrieved: list[RetrievedChunk] | None = None,
        pending: list[ToolCall] | None = None,
        errors: list[str] | None = None,
    ) -> dict[str, Any]:
        update: dict[str, Any] = {
            "decision": decision,
            "answer": decision.answer,
            "citations": list(decision.citations),
            "tool_calls": list(decision.tool_calls),
            "tool_results": list(decision.tool_results),
            "pending_tool_calls": list(pending or []),
            "needs_escalation": decision.needs_escalation,
            "escalation_reason": decision.escalation_reason,
        }
        if retrieved is not None:
            update["retrieved"] = retrieved
        if errors is not None:
            update["errors"] = errors
        return update


__all__ = ["BLOCKED_MARK", "AgentNodes", "context_messages"]
