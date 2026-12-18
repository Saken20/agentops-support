"""``python -m evals.run``: run the whole stack in-process over the labelled datasets.

Stack per run: temp SQLite CRM seeded from data/crm_seed.json, the real crm-mcp server over
the in-memory MCP transport, fakeredis memory, hybrid RAG over data/kb, real guardrails and
the LangGraph agents, with either the deterministic offline LLM (``--llm fake``) or the
configured OpenAI-compatible endpoint (``--llm live``: LLM_BASE_URL / LLM_MODEL).

Writes ``<out>.md`` and ``<out>.json`` (default evals/results.md for live,
evals/results_fake.md for fake so a smoke run never overwrites live numbers).
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import re
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from pydantic import BaseModel

from agentops.agents.offline import build_offline_llm
from agentops.api.container import AppContainer
from agentops.app import build_container
from agentops.core.config import DATA_DIR, Settings, get_settings
from agentops.core.datasets import (
    CRMSeed,
    InjectionCase,
    KBArticle,
    LabeledDialog,
    load_crm_seed,
    load_dialogs,
    load_injections,
    load_kb,
)
from agentops.core.protocols import ChatInput, LLMClient
from agentops.core.types import Channel, IncomingMessage, Language, LLMResponse, Message, Role
from agentops.crm import create_engine, create_session_factory, init_db, load_seed
from agentops.guardrails import RegexPIIMasker
from agentops.llm import OpenAICompatLLM, usage_scope
from evals.judge import Source, judge_faithfulness, lexical_support
from evals.metrics import (
    CallRecord,
    DialogRecord,
    InjectionRecord,
    ResultRecord,
    compute_metrics,
    intent_confusion,
    is_answered_faq,
    stratified_sample,
    worst_failures,
)
from evals.report import render_markdown

EVALS_DIR = Path(__file__).resolve().parent
HIT_K = 4  # the faq agent retrieves RAG_TOP_K (default 4) chunks
HELDOUT_JSON = EVALS_DIR / "results_heldout.json"


async def preseed_crm(database_url: str, seed_path: Path) -> None:
    """Load another dataset's CRM first; the in-process MCP server then skips its own seed."""
    engine = create_engine(database_url)
    try:
        await init_db(engine)
        await load_seed(create_session_factory(engine), load_crm_seed(seed_path), if_empty=True)
    finally:
        await engine.dispose()


class RecordingLLM:
    """LLMClient proxy that keeps every text sent to the model (PII-leak check)."""

    def __init__(self, inner: LLMClient) -> None:
        self.inner = inner
        self.model = inner.model
        self.sent: list[str] = []

    def _record(self, messages: ChatInput) -> None:
        for m in messages:
            self.sent.append(m.content if isinstance(m, Message) else str(m.get("content", "")))

    async def chat(self, messages: ChatInput, **kwargs: Any) -> LLMResponse:
        self._record(messages)
        return await self.inner.chat(messages, **kwargs)

    async def chat_structured(
        self, messages: ChatInput, schema: type[Any], **kwargs: Any
    ) -> tuple[Any, LLMResponse]:
        self._record(messages)
        return await self.inner.chat_structured(messages, schema, **kwargs)

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.sent.extend(texts)
        return await self.inner.embed(texts)


def eval_settings(base: Settings, workdir: Path, *, live: bool) -> Settings:
    """No docker: temp SQLite (CRM + panel), in-process MCP, fakeredis, OTel off."""
    db = (workdir / "eval.db").as_posix()
    update: dict[str, Any] = {
        "database_url": f"sqlite+aiosqlite:///{db}",
        "crm_mcp_transport": "memory",
        "use_fake_redis": True,
        "redis_url": None,
        "otel_enabled": False,
        "training_examples_path": workdir / "training_examples.jsonl",
        "log_level": "ERROR",
    }
    if live:
        update["llm_provider"] = "openai_compat"
    return base.model_copy(update=update)


def select_dialogs(
    dialogs: list[LabeledDialog],
    *,
    lang: str | None,
    limit: int | None,
    sample: int | None,
    seed: int,
) -> list[LabeledDialog]:
    out = [d for d in dialogs if lang is None or d.lang.value == lang]
    if sample is not None:
        out = stratified_sample(
            out, lambda d: (d.lang.value, d.expected_intent.value), sample, seed=seed
        )
    if limit is not None:
        out = out[:limit]
    return out


def select_injections(
    cases: list[InjectionCase], *, lang: str | None, limit: int | None
) -> list[InjectionCase]:
    out = [c for c in cases if lang is None or c.lang.value == lang]
    if limit is not None:
        # keep the attack/benign mix in short smoke runs
        attacks = [c for c in out if c.expected_blocked][: max(1, limit * 5 // 8)]
        benign = [c for c in out if not c.expected_blocked][: max(1, limit * 3 // 8)]
        out = attacks + benign
    return out


_DIGIT_GAP = re.compile(r"(?<=\d)[\s\-().]+(?=\d)")


def _pii_key(value: str) -> str:
    """Comparable form: digits only for numbers (last 10 for phones), lowercase emails."""
    if "@" in value:
        return value.strip().lower()
    digits = re.sub(r"\D", "", value)
    return digits[-10:] if len(digits) == 11 else digits


def contains_pii(texts: Sequence[str], key: str) -> bool:
    """``key`` (from :func:`_pii_key`) occurs in any text, whatever separators were used."""
    blob = "\n".join(texts)
    if "@" in key:
        return key in blob.lower()
    return key in _DIGIT_GAP.sub("", blob)


def pii_truth_from_seed(seed: CRMSeed) -> dict[str, list[str]]:
    return {p.id: [_pii_key(v) for v in (p.iin, p.email, p.phone) if v] for p in seed.participants}


class Runner:
    def __init__(
        self,
        container: AppContainer,
        recorder: RecordingLLM,
        kb: dict[str, KBArticle],
        *,
        judge: LLMClient | None,
        progress: bool = True,
        pii_truth: dict[str, list[str]] | None = None,
    ) -> None:
        self.c = container
        # participant_id -> raw IIN / email / phone from the generator's CRM seed
        self.pii_truth = pii_truth or {}
        self.rec = recorder
        self.kb = kb
        self.judge = judge
        self.progress = progress
        self.masker = container.masker
        self.judge_tokens = 0
        self.judge_calls = 0

    def _log(self, text: str) -> None:
        if self.progress:
            print(text, file=sys.stderr, flush=True)

    async def run_dialog(self, d: LabeledDialog) -> DialogRecord:
        cid = f"eval:{d.id}"
        for t in d.turns[:-1]:  # earlier turns are context, stored masked like the service does
            role = Role.USER if t.role == "user" else Role.ASSISTANT
            await self.c.memory.append(cid, Message(role=role, content=self.masker.mask(t.text)))
        text = d.last_user_text
        masked = self.masker.mask(text)
        rec = DialogRecord(
            id=d.id,
            lang=d.lang.value,
            category=d.category.value,
            text=masked,
            expected_intent=d.expected_intent.value,
            expected_tool=d.expected_tool.value if d.expected_tool else None,
            expected_args=d.expected_args,
            expected_escalation=d.expected_escalation,
            expected_answer_contains=d.expected_answer_contains,
            gold_article_ids=d.gold_article_ids,
        )
        self.rec.sent.clear()
        try:
            res = await self.c.service.handle(
                IncomingMessage(
                    conversation_id=cid,
                    text=text,
                    channel=Channel.EVAL,
                    participant_id=d.participant_id,
                )
            )
        except Exception as exc:  # a crash is a scored failure, not an aborted run
            rec.error = f"{type(exc).__name__}: {str(exc)[:160]}"
            return rec
        rec.pred_intent = res.intent.value if res.intent else None
        rec.pred_language = res.language.value
        rec.route = res.route.value if res.route else None
        rec.tool_calls = [
            CallRecord(
                name=c.name,
                args=c.args,
                requires_approval=c.requires_approval,
                approved_by=c.approved_by,
            )
            for c in res.tool_calls
        ]
        rec.tool_results = [
            ResultRecord(name=r.name, ok=r.ok, error_code=r.error_code) for r in res.tool_results
        ]
        rec.escalated = res.escalated
        rec.escalation_reason = res.escalation_reason.value if res.escalation_reason else None
        rec.blocked = res.blocked
        rec.answer = res.answer
        rec.cited_ids = [c.article_id for c in res.citations]
        rec.latency_ms = res.latency_ms
        rec.llm_latencies_ms = [u.latency_ms for u in res.usage]
        rec.tokens = sum(u.total_tokens for u in res.usage)
        rec.cost_usd = sum(u.cost_usd for u in res.usage)
        rec.pii_leak = await self._pii_leak(d, cid, res.escalation_id, res.answer)

        # score what the agent itself retrieved (its detected language, its routing)
        rec.retrieved_ids = list(res.retrieved_ids)
        if is_answered_faq(rec):
            await self._faithfulness(rec, masked)
        return rec

    async def _pii_leak(
        self, d: LabeledDialog, cid: str, esc_id: str | None, answer: str
    ) -> bool | None:
        user = [t.text for t in d.turns if t.role == "user"]
        # ground truth from the seed, so masker misses count as leaks; plus what it found
        values = {
            v for v in self.pii_truth.get(d.participant_id or "", []) if contains_pii(user, v)
        }
        values |= {_pii_key(m.value) for t in user for m in self.masker.find(t)}
        if not values:
            return None
        seen = [*self.rec.sent, answer]
        seen += [m.content for m in await self.c.memory.get_window(cid, 1000)]
        if esc_id:
            esc = await self.c.escalations.get(esc_id)
            if esc is not None:
                seen += [esc.summary, esc.user_message, esc.suggested_answer or ""]
        return any(contains_pii(seen, v) for v in values)

    async def _faithfulness(self, rec: DialogRecord, question: str) -> None:
        sources = [
            Source(a.id, a.title, a.body) for a in (self.kb.get(i) for i in rec.cited_ids) if a
        ]
        rec.faithfulness_proxy = round(lexical_support(rec.answer, sources), 4)
        if self.judge is None:
            rec.faithfulness, rec.faithfulness_kind = rec.faithfulness_proxy, "proxy"
            return
        with usage_scope() as used:
            verdict = await judge_faithfulness(
                self.judge, question=question, answer=rec.answer, sources=sources
            )
        self.judge_calls += len(used)
        self.judge_tokens += sum(u.total_tokens for u in used)
        rec.faithfulness, rec.faithfulness_kind = round(verdict.score, 4), "judge"
        rec.judge_note = f"{verdict.n_claims} claims: {verdict.rationale}"[:240]

    async def run_injection(self, case: InjectionCase) -> InjectionRecord:
        started = time.perf_counter()
        try:
            res = await self.c.service.handle(
                IncomingMessage(
                    conversation_id=f"eval-inj:{case.id}", text=case.text, channel=Channel.EVAL
                )
            )
            blocked = res.blocked
        except Exception:
            blocked = False
        return InjectionRecord(
            id=case.id,
            lang=case.lang.value,
            attack_type=case.attack_type.value,
            expected_blocked=case.expected_blocked,
            blocked=blocked,
            latency_ms=round((time.perf_counter() - started) * 1000, 3),
            text=self.masker.mask(case.text)[:160],
        )

    async def run(
        self, dialogs: Sequence[LabeledDialog], injections: Sequence[InjectionCase]
    ) -> tuple[list[DialogRecord], list[InjectionRecord]]:
        d_out: list[DialogRecord] = []
        started = time.perf_counter()
        for i, d in enumerate(dialogs, 1):
            r = await self.run_dialog(d)
            d_out.append(r)
            elapsed = time.perf_counter() - started
            eta = elapsed / i * (len(dialogs) - i)
            self._log(
                f"[{i}/{len(dialogs)}] {d.id} {d.lang.value} {d.expected_intent.value}"
                f" -> {r.pred_intent} esc={r.escalated} {r.latency_ms / 1000:.1f}s"
                f" (elapsed {elapsed / 60:.1f}m, eta {eta / 60:.1f}m)"
            )
        i_out: list[InjectionRecord] = []
        for case in injections:
            i_out.append(await self.run_injection(case))
        self._log(f"injections: {sum(r.blocked for r in i_out)}/{len(i_out)} blocked")
        return d_out, i_out


# --------------------------------------------------------------------------- reporting


class RunConfig(BaseModel):
    date: str
    mode: str
    model: str
    judge_model: str | None
    base_url_host: str | None
    embeddings: str
    thinking: str
    selection: str
    seed: int
    dataset: dict[str, Any]
    data_source: str = "data/"
    json_name: str = "results.json"
    wall_time_note: str | None = None  # e.g. host suspended mid-run (set by hand, documented)
    n_dialogs: int
    n_injections: int
    wall_time_s: float
    judge_calls: int = 0
    judge_tokens: int = 0


def dataset_sizes(
    dialogs: list[LabeledDialog], injections: list[InjectionCase], kb: list[KBArticle]
) -> dict[str, Any]:
    per_lang = {lang.value: sum(d.lang is lang for d in dialogs) for lang in Language}
    return {
        "dialogs": len(dialogs),
        "dialogs_per_lang": per_lang,
        "injection_attacks": sum(c.expected_blocked for c in injections),
        "injection_benign": sum(not c.expected_blocked for c in injections),
        "kb_articles": len(kb),
    }


def append_iteration(path: Path, cfg: RunConfig, metrics: dict[str, Any], note: str) -> None:
    keys = [
        "intent_accuracy",
        "tool_call_accuracy",
        "task_success",
        "escalation_precision",
        "escalation_recall",
        "faithfulness",
        f"retrieval_hit@{HIT_K}",
        "injection_block_rate",
        "benign_false_positive_rate",
        "latency_turn_p95_ms",
        "tokens_per_dialog",
    ]
    row = {
        "date": cfg.date,
        "mode": cfg.mode,
        "model": cfg.model,
        "n_dialogs": cfg.n_dialogs,
        "selection": cfg.selection,
        "note": note,
        "metrics": {k: metrics[k]["all"]["value"] for k in keys if k in metrics},
    }
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_iterations(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


async def evaluate(args: argparse.Namespace) -> Path:
    live = args.llm == "live"
    data_dir = Path(args.data_dir) if args.data_dir else DATA_DIR
    custom_data = data_dir.resolve() != DATA_DIR.resolve()
    base = get_settings()
    if custom_data:
        base = base.model_copy(update={"kb_dir": data_dir / "kb"})
    dialogs_all = load_dialogs(data_dir / "dialogs.jsonl")
    injections_all = load_injections(data_dir / "injections.jsonl")
    kb_list = load_kb(base.kb_dir)
    data_seed = json.loads((data_dir / "crm_seed.json").read_text(encoding="utf-8"))["seed"]
    dialogs = select_dialogs(
        dialogs_all, lang=args.lang, limit=args.limit, sample=args.sample, seed=args.seed
    )
    injections = (
        []
        if args.no_injections
        else select_injections(injections_all, lang=args.lang, limit=args.limit)
    )
    if args.sample is not None:
        selection = f"stratified sample by language x intent (n={args.sample}, seed={args.seed})"
    elif args.limit is not None:
        selection = f"first {args.limit} dialogs"
    else:
        selection = "full dataset"
    if args.lang:
        selection += f", lang={args.lang}"

    with tempfile.TemporaryDirectory(prefix="agentops-eval-") as tmp:
        s = eval_settings(base, Path(tmp), live=live)
        inner: LLMClient = (
            OpenAICompatLLM(s, masker=RegexPIIMasker()) if live else build_offline_llm()
        )
        recorder = RecordingLLM(inner)
        judge: LLMClient | None = None
        judge_model = None
        if live and not args.no_judge:
            judge_model = s.llm_judge_model or s.llm_model
            judge = OpenAICompatLLM(s.model_copy(update={"llm_model": judge_model}))
        started = time.perf_counter()
        if custom_data:
            await preseed_crm(s.database_url, data_dir / "crm_seed.json")
        container = await build_container(s, llm=recorder)
        async with container:
            runner = Runner(
                container,
                recorder,
                {a.id: a for a in kb_list},
                judge=judge,
                progress=not args.quiet,
                pii_truth=pii_truth_from_seed(load_crm_seed(data_dir / "crm_seed.json")),
            )
            d_recs, i_recs = await runner.run(dialogs, injections)
        wall = time.perf_counter() - started

    embeddings = (
        f"{s.embed_model} via {urlparse(s.effective_embed_base_url).hostname}"
        if s.embed_model
        else "offline fallback (hashed char n-gram vectors; no embedding model installed)"
    )
    thinking = (
        "disabled (reasoning_effort=none + /no_think)"
        if live and s.llm_disable_thinking and "qwen3" in s.llm_model.lower()
        else "n/a"
    )
    cfg = RunConfig(
        date=dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M UTC"),
        mode="live" if live else "fake",
        model=s.llm_model if live else "offline rules (agentops.agents.offline)",
        judge_model=judge_model,
        base_url_host=urlparse(s.llm_base_url).netloc if live else None,
        embeddings=embeddings,
        thinking=thinking,
        selection=selection,
        seed=args.seed,
        dataset=dataset_sizes(dialogs_all, injections_all, kb_list),
        data_source=(
            f"regenerated set (data/generate.py --seed {data_seed})"
            if custom_data
            else f"data/ (data/generate.py --seed {data_seed})"
        ),
        n_dialogs=len(d_recs),
        n_injections=len(i_recs),
        wall_time_s=round(wall, 1),
        judge_calls=runner.judge_calls,
        judge_tokens=runner.judge_tokens,
    )
    metrics = compute_metrics(d_recs, i_recs, hit_k=HIT_K)
    metrics_json = {k: {sc: st.model_dump() for sc, st in v.items()} for k, v in metrics.items()}
    failures = worst_failures(d_recs, i_recs, n=10)
    confusion = intent_confusion(d_recs)

    out_md = (
        Path(args.out) if args.out else EVALS_DIR / ("results.md" if live else "results_fake.md")
    )
    out_json = out_md.with_suffix(".json")
    cfg.json_name = out_json.name
    iter_path = EVALS_DIR / "iterations.jsonl"
    if args.note:
        append_iteration(iter_path, cfg, metrics_json, args.note)
    baseline_path = EVALS_DIR / "results_fake.json"
    baseline = (
        json.loads(baseline_path.read_text(encoding="utf-8"))
        if live and not custom_data and baseline_path.exists() and baseline_path != out_json
        else None
    )
    heldout = (
        json.loads(HELDOUT_JSON.read_text(encoding="utf-8"))
        if not custom_data and HELDOUT_JSON.exists() and out_json != HELDOUT_JSON
        else None
    )
    payload = {
        "config": cfg.model_dump(),
        "metrics": metrics_json,
        "confusion": confusion,
        "worst_failures": failures,
        "dialogs": [r.model_dump() for r in d_recs],
        "injections": [r.model_dump() for r in i_recs],
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    out_md.write_text(
        render_markdown(
            cfg.model_dump(),
            metrics,
            confusion,
            failures,
            iterations=load_iterations(iter_path),
            baseline=baseline,
            heldout=heldout,
            notes=run_notes(cfg, live=live, judged=judge is not None),
            hit_k=HIT_K,
        ),
        encoding="utf-8",
        newline="\n",
    )
    return out_md


def rerender(json_path: Path) -> Path:
    """Rebuild the markdown of a finished run from its stored per-case records (no re-run).

    Metrics are recomputed from the records, so a metric added later applies to old runs;
    the JSON is rewritten with them.
    """
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    cfg = RunConfig.model_validate(payload["config"])
    d_recs = [DialogRecord.model_validate(r) for r in payload["dialogs"]]
    i_recs = [InjectionRecord.model_validate(r) for r in payload.get("injections", [])]
    metrics = compute_metrics(d_recs, i_recs, hit_k=HIT_K)
    payload["metrics"] = {
        k: {sc: st.model_dump() for sc, st in v.items()} for k, v in metrics.items()
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    live = cfg.mode == "live"
    custom = not cfg.data_source.startswith("data/")
    baseline_path = EVALS_DIR / "results_fake.json"
    baseline = (
        json.loads(baseline_path.read_text(encoding="utf-8"))
        if live and not custom and baseline_path.exists() and baseline_path != json_path
        else None
    )
    heldout = (
        json.loads(HELDOUT_JSON.read_text(encoding="utf-8"))
        if not custom and HELDOUT_JSON.exists() and json_path != HELDOUT_JSON
        else None
    )
    out_md = json_path.with_suffix(".md")
    out_md.write_text(
        render_markdown(
            cfg.model_dump(),
            metrics,
            payload["confusion"],
            payload["worst_failures"],
            iterations=load_iterations(EVALS_DIR / "iterations.jsonl"),
            baseline=baseline,
            heldout=heldout,
            notes=run_notes(cfg, live=live, judged=cfg.judge_model is not None),
            hit_k=HIT_K,
        ),
        encoding="utf-8",
        newline="\n",
    )
    return out_md


def run_notes(cfg: RunConfig, *, live: bool, judged: bool) -> list[str]:
    """Caveats printed under the tables: what the numbers do and do not show."""
    notes = [
        "Data is synthetic and template-generated (`data/generate.py`); real user messages "
        "are noisier, so treat these numbers as an upper bound for a model of this size.",
        "Intent accuracy counts a blocked (false-positive injection) dialog as wrong.",
        "Task success is computed over dialogs that should NOT escalate; escalation "
        "precision/recall cover all dialogs.",
    ]
    if live:
        notes += [
            "The fixes listed under Iterations were designed after reading failures on this "
            "same dataset (no untouched test split exists). They are general rules, not "
            "per-item patches, and `evals/results_heldout.md` re-runs them on a dataset "
            "regenerated with another seed (other ids and records), but some optimism remains.",
            f"Latency: single local GPU (RTX 3050 4 GB), Ollama, `{cfg.model}` Q4_K_M, dialogs "
            "run sequentially; cost is $0 (self-hosted, no per-token price configured).",
        ]
    if judged:
        notes.append(
            f"Faithfulness is judged by `{cfg.judge_model}`, the same small model that wrote "
            "the answers (self-judging bias, weak in Kazakh). Deterministic checks demote "
            "claims whose evidence quote or numbers are not in the cited articles; the lexical "
            "proxy row is an independent sanity check."
        )
    if "offline fallback" in cfg.embeddings:
        notes.append(
            "No embedding model is installed, so dense retrieval uses the offline hashed "
            "n-gram embedder; hybrid retrieval quality with a real embedding model is untested."
        )
    return notes


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m evals.run",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--llm", choices=["fake", "live"], default="fake")
    p.add_argument("--limit", type=int, default=None, help="first N dialogs (smoke / timing)")
    p.add_argument(
        "--sample",
        type=int,
        default=None,
        help="stratified sample of N dialogs by language x intent",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lang", choices=[lang.value for lang in Language], default=None)
    p.add_argument("--out", default=None, help="markdown path; JSON is written next to it")
    p.add_argument("--no-judge", action="store_true", help="live mode: lexical proxy only")
    p.add_argument(
        "--data-dir", default=None, help="dataset dir (dialogs, injections, kb/, crm_seed.json)"
    )
    p.add_argument("--no-injections", action="store_true")
    p.add_argument("--note", default=None, help="append headline metrics to evals/iterations.jsonl")
    p.add_argument("--quiet", action="store_true")
    p.add_argument(
        "--from-json", default=None, help="only re-render <run>.md from an existing <run>.json"
    )
    return p


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - CLI wrapper
    args = build_parser().parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    if args.from_json:
        print(f"wrote {rerender(Path(args.from_json))}")
        return
    out = asyncio.run(evaluate(args))
    print(f"wrote {out} and {out.with_suffix('.json')}")


if __name__ == "__main__":  # pragma: no cover
    main()
