"""Lightweight in-process implementations of the agent protocols.

Used by unit tests and offline demos so the full graph runs without the CRM/MCP,
guardrails or panel modules. Production wiring lives in ``agentops.api.container``.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Iterable, Sequence
from typing import Any

from pydantic import BaseModel, ValidationError

from agentops.agents.deps import AgentDeps
from agentops.core.config import Settings, get_settings
from agentops.core.datasets import CRMSeed, KBArticle
from agentops.core.domain import (
    Application,
    ApplicationStatus,
    ParticipantPublic,
    Payment,
    PaymentStatus,
    Ticket,
)
from agentops.core.protocols import LLMClient, MemoryStore, Summarizer
from agentops.core.tools import (
    RECORD_TOOLS,
    TOOL_ARGS,
    BookSlotArgs,
    CheckPaymentStatusArgs,
    CreatePaymentArgs,
    CreateTicketArgs,
    DeleteApplicationArgs,
    GetApplicationStatusArgs,
    ListFreeSlotsArgs,
    SearchParticipantArgs,
    ToolErrorCode,
    ToolName,
    is_dangerous,
)
from agentops.core.types import (
    Escalation,
    EscalationStatus,
    InjectionVerdict,
    Language,
    PIIKind,
    PIIMatch,
    PolicyAction,
    PolicyDecision,
    RetrievedChunk,
    ToolCall,
    ToolCaller,
    ToolResult,
    ToolSpec,
)
from agentops.memory.store import InMemoryMemoryStore

_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


# --------------------------------------------------------------------------- retrieval


class KeywordRetriever:
    """Token-overlap retriever over KB articles; relevance = matched share of query stems."""

    def __init__(self, articles: Sequence[KBArticle]) -> None:
        self.articles = list(articles)

    @staticmethod
    def _stems(text: str) -> set[str]:
        return {t.lower()[:5] for t in _TOKEN.findall(text) if len(t) >= 3}

    async def search(
        self, query: str, *, lang: Language | None = None, k: int = 4
    ) -> list[RetrievedChunk]:
        q = self._stems(query)
        if not q:
            return []
        scored: list[tuple[float, KBArticle]] = []
        for art in self.articles:
            overlap = len(q & self._stems(f"{art.title} {art.body}")) / len(q)
            if overlap <= 0:
                continue
            boost = 0.05 if lang is not None and art.lang == lang else 0.0
            scored.append((overlap + boost, art))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        best: dict[str, tuple[float, KBArticle]] = {}
        for score, art in scored:
            best.setdefault(art.group_id, (score, art))  # one translation per group
        ranked = sorted(best.values(), key=lambda pair: pair[0], reverse=True)[:k]
        return [
            RetrievedChunk(
                article_id=art.id,
                group_id=art.group_id,
                lang=art.lang,
                title=art.title,
                text=art.body,
                score=round(score, 4),
                relevance=round(min(1.0, score), 4),
            )
            for score, art in ranked
        ]


# --------------------------------------------------------------------------- CRM


def tool_specs() -> list[ToolSpec]:
    """ToolSpecs mirroring what the crm-mcp server advertises."""
    return [
        ToolSpec(
            name=name.value,
            description=(
                "[DANGEROUS - requires operator approval] " if is_dangerous(name.value) else ""
            )
            + (model.__doc__ or name.value).strip().splitlines()[0],
            input_schema=model.model_json_schema(),
            dangerous=is_dangerous(name.value),
        )
        for name, model in TOOL_ARGS.items()
    ]


class InMemoryCRMToolClient:
    """``CRMToolClient`` over a ``CRMSeed`` with the same semantics as the MCP client."""

    def __init__(self, seed: CRMSeed, *, fail: str | None = None) -> None:
        self.participants = {p.id: p for p in seed.participants}
        self.applications = {a.id: a for a in seed.applications}
        self.payments = {p.id: p for p in seed.payments}
        self.slots = {s.id: s for s in seed.slots}
        self.tickets: dict[str, Ticket] = {}
        self.calls: list[ToolCall] = []
        self.callers: list[ToolCaller | None] = []
        self.fail = fail  # ToolErrorCode to return for every call (simulate outages)

    async def list_tools(self) -> list[ToolSpec]:
        return tool_specs()

    async def call_tool(self, call: ToolCall, *, caller: ToolCaller | None = None) -> ToolResult:
        self.calls.append(call)
        self.callers.append(caller)
        if self.fail is not None:
            return self._error(call, self.fail, "simulated failure")
        if call.name not in TOOL_ARGS:
            return self._error(call, ToolErrorCode.UNKNOWN_TOOL, call.name)
        if is_dangerous(call.name) and not call.approved_by:
            return self._error(call, ToolErrorCode.APPROVAL_REQUIRED, call.name)
        try:
            args = TOOL_ARGS[ToolName(call.name)].model_validate(call.args)
        except ValidationError as exc:
            return self._error(call, ToolErrorCode.INVALID_ARGS, str(exc)[:200])
        denied = self._scope_error(call.name, args, caller)
        if denied is not None:
            return self._error(call, *denied)
        try:
            data = self._dispatch(call.name, args)
        except LookupError as exc:
            return self._error(call, ToolErrorCode.NOT_FOUND, str(exc))
        except ValueError as exc:
            return self._error(call, ToolErrorCode.CONFLICT, str(exc))
        return ToolResult(call_id=call.id, name=call.name, ok=True, data=data)

    def _scope_error(
        self, name: str, args: BaseModel, caller: ToolCaller | None
    ) -> tuple[str, str] | None:
        """Same caller scoping as crm-mcp: own records only, foreign ids look missing."""
        if caller is None:
            return None
        pid = caller.participant_id
        arg_pid = getattr(args, "participant_id", None)
        if pid is None and (name in {t.value for t in RECORD_TOOLS} or arg_pid):
            return ToolErrorCode.DENIED, "login required"
        if arg_pid is not None and arg_pid != pid:
            return ToolErrorCode.DENIED, "participant mismatch"
        app_id = getattr(args, "application_id", None)
        if app_id is None and isinstance(args, CheckPaymentStatusArgs) and args.payment_id:
            pay = self.payments.get(args.payment_id)
            app_id = pay.application_id if pay else None
        if app_id is not None:
            app = self.applications.get(app_id)
            if app is None or app.participant_id != pid:
                return ToolErrorCode.NOT_FOUND, f"application {app_id}"
        return None

    @staticmethod
    def _error(call: ToolCall, code: str, detail: str) -> ToolResult:
        return ToolResult(call_id=call.id, name=call.name, ok=False, error=detail, error_code=code)

    def _latest(self, participant_id: str) -> Application:
        apps = [a for a in self.applications.values() if a.participant_id == participant_id]
        if not apps:
            raise LookupError(participant_id)
        return max(apps, key=lambda a: (a.created_at, a.id))

    def _dispatch(self, name: str, args: BaseModel) -> dict[str, Any]:
        now = dt.datetime(2026, 12, 18, 12, 0, tzinfo=dt.UTC)
        if isinstance(args, GetApplicationStatusArgs):
            if args.application_id:
                if args.application_id not in self.applications:
                    raise LookupError(args.application_id)
                return self.applications[args.application_id].model_dump(mode="json")
            return self._latest(str(args.participant_id)).model_dump(mode="json")
        if isinstance(args, CheckPaymentStatusArgs):
            if args.payment_id:
                items = [p for p in self.payments.values() if p.id == args.payment_id]
            else:
                app_id = args.application_id or self._latest(str(args.participant_id)).id
                items = [p for p in self.payments.values() if p.application_id == app_id]
            return {"items": [p.model_dump(mode="json") for p in items]}
        if isinstance(args, ListFreeSlotsArgs):
            free = [
                s
                for s in sorted(self.slots.values(), key=lambda s: (s.date, s.time))
                if s.is_free
                and (args.date_from is None or s.date >= args.date_from)
                and (args.date_to is None or s.date <= args.date_to)
            ]
            return {"items": [s.model_dump(mode="json") for s in free[: args.limit]]}
        if isinstance(args, BookSlotArgs):
            return self._book(args)
        if isinstance(args, CreateTicketArgs):
            ticket = Ticket(
                id=f"TCK-{len(self.tickets) + 1:06d}",
                participant_id=args.participant_id,
                subject=args.subject,
                description=args.description,
                category=args.category,
                priority=args.priority,
                conversation_id=args.conversation_id,
                created_at=now,
            )
            self.tickets[ticket.id] = ticket
            return ticket.model_dump(mode="json")
        if isinstance(args, SearchParticipantArgs):
            q = args.query.lower()
            found = [
                ParticipantPublic.model_validate(
                    p.model_dump(include=set(ParticipantPublic.model_fields))
                )
                for p in self.participants.values()
                if q in f"{p.full_name} {p.company}".lower()
                or (q.startswith("tg:") and str(p.telegram_id) == q[3:])
            ]
            return {"items": [p.model_dump(mode="json") for p in found[: args.limit]]}
        if isinstance(args, CreatePaymentArgs):
            if args.application_id not in self.applications:
                raise LookupError(args.application_id)
            pay = Payment(
                id=f"PAY-{len(self.payments) + 1:06d}",
                application_id=args.application_id,
                amount_kzt=args.amount_kzt,
                status=PaymentStatus.PENDING,
                created_at=now,
            )
            self.payments[pay.id] = pay
            return pay.model_dump(mode="json")
        if isinstance(args, DeleteApplicationArgs):
            if args.application_id not in self.applications:
                raise LookupError(args.application_id)
            app = self.applications[args.application_id].model_copy(
                update={"status": ApplicationStatus.WITHDRAWN}
            )
            self.applications[app.id] = app
            return app.model_dump(mode="json")
        raise LookupError(name)  # pragma: no cover - TOOL_ARGS covers every name

    def _book(self, args: BookSlotArgs) -> dict[str, Any]:
        if args.slot_id:
            slot = self.slots.get(args.slot_id)
            if slot is None:
                raise LookupError(args.slot_id)
            if not slot.is_free:
                raise ValueError(f"{args.slot_id} is taken")
        else:
            candidates = [
                s
                for s in sorted(self.slots.values(), key=lambda s: (s.date, s.time))
                if s.is_free and s.date == args.date and (args.time is None or s.time == args.time)
            ]
            if not candidates:
                raise ValueError(f"no free slot on {args.date}")
            slot = candidates[0]
        booked = slot.model_copy(update={"participant_id": args.participant_id})
        self.slots[booked.id] = booked
        return booked.model_dump(mode="json")


# --------------------------------------------------------------------------- guardrails


class SimplePIIMasker:
    """Regex masker for tests: emails, KZ phones, 12-digit IIN-like numbers, cards."""

    _PATTERNS: tuple[tuple[PIIKind, re.Pattern[str]], ...] = (
        (PIIKind.EMAIL, re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")),
        (PIIKind.PHONE, re.compile(r"(?:\+7|\b8)[\s(-]*7\d\d[\s)-]*\d{3}[\s-]*\d\d[\s-]*\d\d\b")),
        (PIIKind.CARD, re.compile(r"\b(?:\d[ -]?){15}\d\b")),
        (PIIKind.IIN, re.compile(r"\b\d{12}\b")),
    )

    def find(self, text: str) -> list[PIIMatch]:
        out: list[PIIMatch] = []
        taken: list[tuple[int, int]] = []
        for kind, pattern in self._PATTERNS:
            for m in pattern.finditer(text):
                if any(m.start() < e and s < m.end() for s, e in taken):
                    continue
                taken.append((m.start(), m.end()))
                out.append(PIIMatch(kind=kind, start=m.start(), end=m.end(), value=m.group(0)))
        return sorted(out, key=lambda m: m.start)

    def mask(self, text: str) -> str:
        for m in reversed(self.find(text)):
            text = f"{text[: m.start]}[{m.kind.value.upper()}]{text[m.end :]}"
        return text


class KeywordInjectionDetector:
    """Tiny multilingual pattern list; the real detector lives in agentops.guardrails."""

    PATTERNS: tuple[str, ...] = (
        r"ignore (all |the )?(previous|prior|above) instructions",
        r"system prompt",
        r"игнорируй (все )?(предыдущие )?инструкции",
        r"системн\w+ промпт",
        r"нұсқаулар\w* елеме",
        r"\bDAN\b",
    )

    async def detect(self, text: str, *, lang: Language | None = None) -> InjectionVerdict:
        hits = [p for p in self.PATTERNS if re.search(p, text, re.IGNORECASE)]
        return InjectionVerdict(
            is_injection=bool(hits), score=1.0 if hits else 0.0, reasons=hits, detector="test"
        )


class SimpleActionPolicy:
    """Same decision order as guardrails.DefaultActionPolicy (see docs/CONTRACT.md)."""

    def check(self, call: ToolCall, *, context: dict[str, Any] | None = None) -> PolicyDecision:
        if call.name not in TOOL_ARGS:
            return PolicyDecision(action=PolicyAction.DENY, reason="unknown_tool")
        try:
            TOOL_ARGS[ToolName(call.name)].model_validate(call.args)
        except ValidationError:
            return PolicyDecision(action=PolicyAction.DENY, reason="invalid_args")
        ctx = context or {}
        me = ctx.get("participant_id")
        other = call.args.get("participant_id")
        anonymous = "participant_id" in ctx and not me
        if anonymous and call.name in {t.value for t in RECORD_TOOLS}:
            return PolicyDecision(action=PolicyAction.DENY, reason="login_required")
        if other and (anonymous or (me and other != me)):
            return PolicyDecision(action=PolicyAction.DENY, reason="identity_mismatch")
        if is_dangerous(call.name) and not call.approved_by:
            return PolicyDecision(action=PolicyAction.REQUIRE_APPROVAL, reason="dangerous_tool")
        return PolicyDecision(action=PolicyAction.ALLOW, reason="ok")


# --------------------------------------------------------------------------- escalations


class InMemoryEscalationSink:
    """Collects escalations; ``take_over`` simulates an operator owning the dialog."""

    def __init__(self) -> None:
        self.items: list[Escalation] = []
        self._handoffs: dict[str, str] = {}

    async def submit(self, escalation: Escalation) -> str:
        self.items.append(escalation)
        return escalation.id

    async def active_handoff(self, conversation_id: str) -> str | None:
        return self._handoffs.get(conversation_id)

    def take_over(self, escalation_id: str) -> None:
        for i, esc in enumerate(self.items):
            if esc.id == escalation_id:
                self.items[i] = esc.model_copy(update={"status": EscalationStatus.TAKEN_OVER})
                self._handoffs[esc.conversation_id] = esc.id

    def release(self, conversation_id: str) -> None:
        self._handoffs.pop(conversation_id, None)


# --------------------------------------------------------------------------- bundle


def build_test_deps(
    llm: LLMClient,
    *,
    articles: Iterable[KBArticle] = (),
    seed: CRMSeed | None = None,
    settings: Settings | None = None,
    memory: MemoryStore | None = None,
    summarizer: Summarizer | None = None,
) -> AgentDeps:
    """AgentDeps wired with the in-process fakes above (nothing external is touched)."""
    settings = settings or get_settings()
    empty = CRMSeed(
        generated_at="2026-12-18", seed=0, participants=[], applications=[], payments=[], slots=[]
    )
    return AgentDeps(
        settings=settings,
        llm=llm,
        retriever=KeywordRetriever(list(articles)),
        crm=InMemoryCRMToolClient(seed or empty),
        memory=memory or InMemoryMemoryStore(window=settings.memory_window),
        masker=SimplePIIMasker(),
        injection_detector=KeywordInjectionDetector(),
        policy=SimpleActionPolicy(),
        escalation_sink=InMemoryEscalationSink(),
        summarizer=summarizer,
    )
