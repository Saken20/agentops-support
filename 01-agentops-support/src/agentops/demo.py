"""``python -m agentops.demo``: the three Definition-of-Done scenarios as a readable transcript.

1. Kazakh FAQ question -> grounded answer with a citation.
2. "какой статус моей заявки?" from a logged-in participant -> MCP tool call.
3. Complaint -> escalation in the operator queue -> operator approves the draft (edits it when
   the model left none) -> reply delivered.

By default it runs standalone (temp SQLite CRM seeded from data/, in-process MCP server,
fakeredis) against the configured LLM; ``--use-env-infra`` uses DATABASE_URL / CRM_MCP_URL /
REDIS_URL as configured (docker compose).
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import TextIO

from agentops.agents.offline import build_offline_llm
from agentops.api.container import AppContainer
from agentops.app import build_container
from agentops.core.config import Settings, get_settings
from agentops.core.protocols import LLMClient
from agentops.core.types import (
    Channel,
    Escalation,
    EscalationStatus,
    IncomingMessage,
    Language,
    TurnResult,
)
from agentops.panel.actions import OperatorOutcome
from agentops.panel.schemas import OperatorMessage

DEMO_PARTICIPANT = "PRT-00001"
DEFAULT_OPERATOR = "demo-operator"


@dataclass(frozen=True)
class Scenario:
    title: str
    conversation_id: str
    text: str
    participant_id: str | None = None


SCENARIOS: tuple[Scenario, ...] = (
    Scenario(
        "1. FAQ in Kazakh -> answer with citation",
        "demo:faq-kk",
        "Технопарк резиденті болу үшін не істеу керек?",
    ),
    Scenario(
        "2. Application status -> MCP tool call",
        "demo:status-ru",
        "Какой статус моей заявки?",
        DEMO_PARTICIPANT,
    ),
    Scenario(
        "3. Complaint -> escalation -> operator approves the draft (or edits it)",
        "demo:complaint-ru",
        "Я уже месяц жду решения по заявке, это возмутительно! Хочу подать жалобу.",
        DEMO_PARTICIPANT,
    ),
)


@dataclass
class DemoReport:
    turns: list[TurnResult] = field(default_factory=list)
    queue: list[Escalation] = field(default_factory=list)
    approval: OperatorOutcome | None = None
    delivered: list[OperatorMessage] = field(default_factory=list)


def standalone_settings(base: Settings, workdir: Path) -> Settings:
    """No-docker variant: temp SQLite CRM + panel DB, in-process MCP server, fakeredis."""
    db = (workdir / "demo.db").as_posix()
    return base.model_copy(
        update={
            "database_url": f"sqlite+aiosqlite:///{db}",
            "crm_mcp_transport": "memory",
            "use_fake_redis": True,
            "redis_url": None,
            "training_examples_path": workdir / "training_examples.jsonl",
        }
    )


class _Printer:
    def __init__(self, out: TextIO, settings: Settings, jaeger_ui: str) -> None:
        self.out = out
        self.settings = settings
        self.jaeger_ui = jaeger_ui.rstrip("/")

    def line(self, text: str = "") -> None:
        print(text, file=self.out)

    def header(self, title: str) -> None:
        self.line()
        self.line("=" * 78)
        self.line(title)
        self.line("=" * 78)

    def turn(self, sc: Scenario, res: TurnResult) -> None:
        who = sc.participant_id or "anonymous"
        self.line(f"USER ({who}): {sc.text}")
        self.line(f"BOT  [{res.language.value}]: {res.answer}")
        intent = res.intent.value if res.intent else "-"
        route = res.route.value if res.route else "-"
        self.line(
            f"  intent={intent} route={route} confidence={res.confidence:.2f} "
            f"escalated={res.escalated} blocked={res.blocked}"
        )
        for c in res.citations:
            self.line(f"  citation: [{c.article_id}] {c.title} ({c.lang.value})")
        for call in res.tool_calls:
            approval = " (needs operator approval)" if call.requires_approval else ""
            self.line(f"  tool call: {call.name}({call.args}){approval}")
        for tr in res.tool_results:
            status = "ok" if tr.ok else f"error {tr.error_code}"
            self.line(f"  tool result: {tr.name} -> {status} in {tr.latency_ms:.0f} ms")
        if res.escalation_id:
            reason = res.escalation_reason.value if res.escalation_reason else "-"
            self.line(f"  escalation: {res.escalation_id} reason={reason}")
        tokens = sum(u.total_tokens for u in res.usage)
        cost = sum(u.cost_usd for u in res.usage)
        self.line(
            f"  llm_calls={len(res.usage)} tokens={tokens} cost_usd={cost:.6f} "
            f"latency_ms={res.latency_ms:.0f}"
        )
        if res.trace_id:
            otel = self.settings.otel_enabled
            link = f"  -> {self.jaeger_ui}/trace/{res.trace_id}" if otel else ""
            self.line(f"  trace_id={res.trace_id}{link}")


async def run_scenarios(
    container: AppContainer,
    *,
    out: TextIO = sys.stdout,
    operator: str = DEFAULT_OPERATOR,
    jaeger_ui: str = "http://localhost:16686",
) -> DemoReport:
    """Run the three scenarios on an already built container and print the transcript."""
    p = _Printer(out, container.settings, jaeger_ui)
    report = DemoReport()
    p.line(f"LLM: {container.llm.model}")
    for sc in SCENARIOS:
        p.header(sc.title)
        res = await container.service.handle(
            IncomingMessage(
                conversation_id=sc.conversation_id,
                text=sc.text,
                channel=Channel.WEB,
                participant_id=sc.participant_id,
            )
        )
        report.turns.append(res)
        p.turn(sc, res)

    complaint = report.turns[-1]
    report.queue = await container.escalations.list(EscalationStatus.PENDING)
    p.line()
    p.line(f"OPERATOR PANEL: {len(report.queue)} pending escalation(s)")
    for esc in report.queue:
        p.line(f"  {esc.id} [{esc.reason.value}, {esc.language.value}] {esc.summary[:100]}")
    if not complaint.escalated or complaint.escalation_id is None:
        p.line("  (complaint was not escalated; nothing to approve)")
        return report

    pending = await container.escalations.get(complaint.escalation_id)
    draft = pending.suggested_answer if pending else None
    p.line(f"  agent draft: {draft or '(none: operator must edit)'}")
    if draft:
        report.approval = await container.actions.approve(complaint.escalation_id, operator)
    else:
        text = _fallback_reply(complaint.language)
        report.approval = await container.actions.edit(complaint.escalation_id, operator, text)
    p.line(
        f"  {operator} -> {report.approval.escalation.status.value}; "
        f"sent: {report.approval.sent_text}"
    )
    if report.approval.example is not None:
        p.line(
            f"  training example saved: {report.approval.example.kind} "
            f"-> {container.settings.training_examples_path}"
        )
    report.delivered = await container.escalations.list_operator_messages(complaint.conversation_id)
    p.line(f"  delivered to web widget: {len(report.delivered)} message(s)")
    return report


def _fallback_reply(lang: Language) -> str:
    return {
        Language.KK: "Кешіріңіз! Өтініміңізді бүгін тексеріп, нәтижесін хабарлаймыз.",
        Language.RU: "Извините за ожидание! Мы проверим заявку сегодня и сообщим результат.",
        Language.EN: "Sorry for the wait! We will check your application today and reply.",
    }[lang]


async def run_demo(
    settings: Settings | None = None,
    *,
    llm: LLMClient | None = None,
    standalone: bool = True,
    out: TextIO = sys.stdout,
    operator: str = DEFAULT_OPERATOR,
) -> DemoReport:
    base = settings or get_settings()
    with tempfile.TemporaryDirectory(prefix="agentops-demo-") as tmp:
        s = standalone_settings(base, Path(tmp)) if standalone else base
        container = await build_container(s, llm=llm)
        async with container:
            return await run_scenarios(container, out=out, operator=operator)


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - CLI wrapper
    parser = argparse.ArgumentParser(prog="python -m agentops.demo", description=__doc__)
    parser.add_argument(
        "--llm",
        choices=["configured", "offline"],
        default="configured",
        help="configured = LLM_BASE_URL/LLM_MODEL from env; offline = deterministic rules",
    )
    parser.add_argument("--use-env-infra", action="store_true", help="use configured DB/MCP/Redis")
    parser.add_argument("--operator", default=DEFAULT_OPERATOR)
    parser.add_argument("--verbose", action="store_true", help="keep INFO JSON logs on stderr")
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # kk letters on Windows consoles
    settings = get_settings()
    if not args.verbose:
        settings = settings.model_copy(update={"log_level": "WARNING"})
    llm = build_offline_llm() if args.llm == "offline" else None
    asyncio.run(
        run_demo(
            settings,
            llm=llm,
            standalone=not args.use_env_infra,
            operator=args.operator,
        )
    )


if __name__ == "__main__":  # pragma: no cover
    main()
