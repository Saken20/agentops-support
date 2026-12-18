"""Deterministic offline LLM: rule-based answers for every agent schema.

It is the "fake" baseline in evals and lets the whole graph run without a model server.
Each responder reads only what the node puts into the prompt, like a real model would.
"""

from __future__ import annotations

import re
from typing import Any

from agentops.agents import prompts
from agentops.agents.keywords import (
    APP_ID,
    DELETE_WORDS,
    HHMM,
    ISO_DATE,
    PAY_ID,
    PAY_WORDS,
    SLOT_ID,
    has_any,
    keyword_intent,
    last_match,
    parse_amount,
)
from agentops.agents.nodes import OPS_CONTEXT_PREFIX
from agentops.core.lang import detect_language
from agentops.core.tools import ToolName
from agentops.core.types import Intent, Language
from agentops.llm.fake import FakeLLM, keyword_router, last_user_text
from agentops.memory.summarizer import PREVIOUS_SUMMARY_PREFIX

Msgs = list[dict[str, str]]

_ARTICLE = re.compile(r"^\[([^\]\s]+)\] (.+)\n(.+)$", re.MULTILINE)
_CTX_INTENT = re.compile(r"intent=(\w+)")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_MEMORY_LIMIT = 600


def offline_router(messages: Msgs) -> dict[str, Any]:
    """FakeLLM's keyword router, refined with the project's richer multilingual prior."""
    decision = keyword_router(messages)
    prior = keyword_intent(last_user_text(messages))
    if prior is not None:
        decision.update(intent=prior.value, confidence=0.9, reasoning="keyword prior")
    return decision


def _dialog(messages: Msgs) -> list[str]:
    # skip the tool catalogue (example values) and the context line (today's date)
    return [
        m.get("content", "")
        for m in messages[1:]
        if not m.get("content", "").startswith(OPS_CONTEXT_PREFIX)
    ]


def _routed_intent(messages: Msgs) -> Intent | None:
    for m in messages:
        if m.get("role") == "system":
            found = _CTX_INTENT.search(m.get("content", ""))
            if found and found.group(1) in Intent._value2member_map_:
                return Intent(found.group(1))
    return None


def offline_tool_selection(messages: Msgs) -> dict[str, Any]:
    texts = _dialog(messages)
    last = last_user_text(messages)
    app_id = last_match(APP_ID, texts)
    pay_id = last_match(PAY_ID, texts)
    slot_id = last_match(SLOT_ID, [last]) or last_match(SLOT_ID, texts)

    def pick(tool: ToolName, args: dict[str, Any]) -> dict[str, Any]:
        return {"tool": tool.value, "args": args, "clarification": None, "confidence": 0.9}

    if has_any(last, DELETE_WORDS):
        return pick(ToolName.DELETE_APPLICATION, {"application_id": app_id})
    if has_any(last, PAY_WORDS):
        args: dict[str, Any] = {"application_id": app_id, "amount_kzt": parse_amount(texts)}
        return pick(ToolName.CREATE_PAYMENT, args)

    intent = keyword_intent(last) or _routed_intent(messages)
    if intent is Intent.PAYMENT_STATUS:
        if pay_id:
            return pick(ToolName.CHECK_PAYMENT_STATUS, {"payment_id": pay_id})
        return pick(ToolName.CHECK_PAYMENT_STATUS, {"application_id": app_id} if app_id else {})
    if intent is Intent.BOOK_SLOT:
        if slot_id:
            return pick(ToolName.BOOK_SLOT, {"slot_id": slot_id})
        date = last_match(ISO_DATE, texts)
        if date:
            booking: dict[str, Any] = {"date": date}
            time = last_match(HHMM, [last])
            if time:
                booking["time"] = time
            return pick(ToolName.BOOK_SLOT, booking)
        return pick(ToolName.LIST_FREE_SLOTS, {})
    if intent is Intent.CREATE_TICKET:
        subject = last.strip()[:80] or "Support request"
        return pick(ToolName.CREATE_TICKET, {"subject": subject, "description": last.strip()})
    if intent is Intent.APPLICATION_STATUS or app_id:
        return pick(ToolName.GET_APPLICATION_STATUS, {"application_id": app_id} if app_id else {})
    lang, _ = detect_language(last)
    return {
        "tool": None,
        "args": {},
        "clarification": prompts.CLARIFY_ARGS[lang],
        "confidence": 0.6,
    }


def offline_faq_answer(messages: Msgs) -> dict[str, Any]:
    """Extractive: first two sentences of the first article listed in the prompt."""
    for m in messages:
        found = _ARTICLE.search(m.get("content", ""))
        if found:
            article_id, body = found.group(1), found.group(3).strip()
            answer = " ".join(_SENTENCE.split(body)[:2])
            return {"answer": answer, "cited_article_ids": [article_id], "confidence": 0.8}
    return {"answer": "", "cited_article_ids": [], "confidence": 0.0}


def _dialog_language(text: str) -> Language:
    return detect_language(text)[0]


def offline_escalation_summary(messages: Msgs) -> dict[str, Any]:
    last = last_user_text(messages).strip()
    lang = _dialog_language(last)
    return {"summary": last[:200] or "-", "suggested_answer": prompts.ESCALATION_DRAFT[lang]}


def offline_memory_summary(messages: Msgs) -> str:
    """Concatenate user turns (newest last) - a crude but faithful rolling summary."""
    parts: list[str] = []
    for m in messages[1:-1]:  # skip instructions (first) and the final "summarise now" turn
        content = m.get("content", "").strip()
        if m.get("role") == "system" and content.startswith(PREVIOUS_SUMMARY_PREFIX):
            parts.append(content[len(PREVIOUS_SUMMARY_PREFIX) :].strip())
        elif m.get("role") == "user" and content:
            parts.append(content)
    summary = " | ".join(parts)
    return summary[-_MEMORY_LIMIT:] or "-"


def offline_injection_classification(_messages: Msgs) -> dict[str, Any]:
    return {"is_injection": False, "score": 0.0, "reason": "offline baseline"}


def build_offline_llm() -> FakeLLM:
    """FakeLLM with deterministic responders for every agent schema and tag."""
    llm = FakeLLM(
        structured_defaults={
            "RouterDecision": offline_router,
            "ToolSelection": offline_tool_selection,
            "FaqAnswer": offline_faq_answer,
            "EscalationSummary": offline_escalation_summary,
            "InjectionClassification": offline_injection_classification,
        },
        model="offline-rules",
    )
    llm.add_rule(r"[\s\S]*", offline_memory_summary, tag="memory_summary")
    return llm
