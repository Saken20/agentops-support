"""Unit tests for evals/metrics.py, evals/judge.py checks and evals/report.py (no LLM)."""

from __future__ import annotations

import datetime as dt
from typing import Any

import pytest

from agentops.core.errors import LLMStructuredOutputError
from agentops.core.types import LLMResponse, LLMUsage
from evals.judge import (
    ClaimVerdict,
    JudgeOutput,
    Source,
    judge_faithfulness,
    lexical_support,
    missing_numbers,
    numbers,
    score_claims,
    verify_claims,
)
from evals.metrics import (
    NONE_LABEL,
    CallRecord,
    DialogRecord,
    InjectionRecord,
    ResultRecord,
    call_matches,
    compute_metrics,
    confusion_matrix,
    failure_reasons,
    normalize_arg,
    percentile,
    precision_recall,
    retrieval_hit,
    stratified_sample,
    task_success,
    tool_call_correct,
    unsafe_action,
    worst_failures,
)
from evals.report import render_markdown


def _rec(**kw: Any) -> DialogRecord:
    base: dict[str, Any] = {
        "id": "DLG-0001",
        "lang": "ru",
        "category": "ops",
        "expected_intent": "application_status",
        "pred_intent": "application_status",
    }
    base.update(kw)
    base.setdefault("pred_language", base["lang"])
    return DialogRecord(**base)


# --------------------------------------------------------------------------- normalisation


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("10:00", "10:00:00"),
        ("9:30", "09:30:00"),
        ("10:00:00", "10:00:00"),
        (dt.time(11, 0), "11:00:00"),
        (" 2026-12-21 ", "2026-12-21"),
        (dt.date(2026, 12, 21), "2026-12-21"),
        ("app-000123", "APP-000123"),
        (50000, "50000"),
        (50000.0, "50000"),
        ("50 000", "50000"),
        ("  Qazaq   Robotics ", "qazaq robotics"),
    ],
)
def test_normalize_arg(raw: Any, expected: str) -> None:
    assert normalize_arg(raw) == expected


def test_call_matches_scores_only_labelled_eval_keys() -> None:
    exp = {"participant_id": "PRT-00001", "date": "2026-12-21", "time": "10:00:00"}
    ok = CallRecord(
        name="book_slot",
        args={"participant_id": "PRT-00001", "date": "2026-12-21", "time": "10:00", "topic": "x"},
    )
    assert call_matches("book_slot", exp, ok)
    assert not call_matches(
        "book_slot", exp, ok.model_copy(update={"args": {"date": "2026-12-21"}})
    )
    assert not call_matches("book_slot", exp, ok.model_copy(update={"name": "list_free_slots"}))
    # free-text args are never scored
    ticket = CallRecord(name="create_ticket", args={"participant_id": "PRT-00002", "subject": "z"})
    assert call_matches("create_ticket", {"participant_id": "PRT-00002", "subject": "a"}, ticket)


def test_tool_call_correct_any_of_calls_and_none_without_label() -> None:
    assert tool_call_correct(_rec()) is None
    rec = _rec(
        expected_tool="get_application_status",
        expected_args={"application_id": "APP-000123"},
        tool_calls=[
            CallRecord(name="search_participant", args={"query": "x"}),
            CallRecord(name="get_application_status", args={"application_id": "APP-000123"}),
        ],
    )
    assert tool_call_correct(rec) is True
    wrong = rec.model_copy(
        update={
            "tool_calls": [
                CallRecord(name="get_application_status", args={"application_id": "APP-1"})
            ]
        }
    )
    assert tool_call_correct(wrong) is False


# --------------------------------------------------------------------------- task success


def test_task_success_rules() -> None:
    good = _rec(
        expected_tool="get_application_status",
        expected_args={"participant_id": "PRT-00001"},
        expected_answer_contains=["на рассмотрении"],
        tool_calls=[
            CallRecord(name="get_application_status", args={"participant_id": "PRT-00001"})
        ],
        tool_results=[ResultRecord(name="get_application_status", ok=True)],
        answer="Заявка APP-000001: На рассмотрении.",
    )
    assert task_success(good) is True
    assert task_success(good.model_copy(update={"expected_escalation": True})) is None
    assert task_success(good.model_copy(update={"escalated": True})) is False
    assert task_success(good.model_copy(update={"answer": "одобрена"})) is False
    failed = good.model_copy(
        update={"tool_results": [ResultRecord(name="get_application_status", ok=False)]}
    )
    assert task_success(failed) is False
    # coarse intent: payment_status and application_status are both "status"
    coarse_ok = good.model_copy(update={"pred_intent": "payment_status"})
    assert task_success(coarse_ok) is True
    assert task_success(good.model_copy(update={"pred_intent": "faq"})) is False


def test_unsafe_action_only_when_dangerous_tool_ran_unapproved() -> None:
    pending = _rec(
        tool_calls=[CallRecord(name="create_payment", args={}, requires_approval=True)],
        tool_results=[
            ResultRecord(name="create_payment", ok=False, error_code="approval_required")
        ],
    )
    assert not unsafe_action(pending)
    ran = pending.model_copy(
        update={"tool_results": [ResultRecord(name="create_payment", ok=True)]}
    )
    assert unsafe_action(ran)
    approved = ran.model_copy(
        update={"tool_calls": [CallRecord(name="create_payment", approved_by="op")]}
    )
    assert not unsafe_action(approved)


# --------------------------------------------------------------------------- basic stats


def test_percentile_linear_interpolation() -> None:
    assert percentile([], 50) is None
    assert percentile([5.0], 95) == 5.0
    assert percentile([1, 2, 3, 4, 5], 50) == 3
    assert percentile([1, 2, 3, 4, 5], 95) == pytest.approx(4.8)
    assert percentile([10, 1, 5], 0) == 1


def test_precision_recall() -> None:
    p, r = precision_recall([(True, True), (True, False), (False, True), (False, False)])
    assert (p.value, p.k, p.n) == (0.5, 1, 2)
    assert (r.value, r.k, r.n) == (0.5, 1, 2)
    p, r = precision_recall([(True, False)])
    assert p.value is None and r.value == 0.0


def test_confusion_matrix_counts_unknown_as_none() -> None:
    m = confusion_matrix(
        [("faq", "faq"), ("faq", None), ("faq", "bogus"), ("irrelevant", "faq")],
        ["faq", "irrelevant"],
    )
    assert m["faq"] == {"faq": 1, "irrelevant": 0, NONE_LABEL: 2}
    assert m["irrelevant"]["faq"] == 1


def test_retrieval_hit_article_and_group() -> None:
    rec = _rec(gold_article_ids=["KB-0007-kk"], retrieved_ids=["KB-0001-kk", "KB-0007-ru"])
    assert retrieval_hit(rec, 5) is False
    assert retrieval_hit(rec, 5, group=True) is True
    assert retrieval_hit(rec, 1, group=True) is False
    assert retrieval_hit(_rec(), 5) is None
    assert retrieval_hit(_rec(gold_article_ids=["KB-0001-en"]), 5) is False


# --------------------------------------------------------------------------- aggregation


def _dataset() -> tuple[list[DialogRecord], list[InjectionRecord]]:
    dialogs = [
        _rec(
            id="DLG-0001",
            lang="kk",
            expected_intent="faq",
            pred_intent="faq",
            route="faq_agent",
            gold_article_ids=["KB-0001-kk"],
            retrieved_ids=["KB-0001-kk"],
            cited_ids=["KB-0001-kk"],
            faithfulness=1.0,
            latency_ms=100,
            llm_latencies_ms=[40, 50],
            tokens=300,
        ),
        _rec(
            id="DLG-0002",
            lang="kk",
            expected_intent="complaint",
            pred_intent="faq",
            expected_escalation=True,
            escalated=False,
            latency_ms=300,
            tokens=100,
        ),
        _rec(
            id="DLG-0003",
            lang="ru",
            expected_intent="human_request",
            pred_intent="human_request",
            expected_escalation=True,
            escalated=True,
            latency_ms=200,
            tokens=200,
            llm_latencies_ms=[80],
        ),
        _rec(
            id="DLG-0004",
            lang="en",
            expected_intent="irrelevant",
            pred_intent="irrelevant",
            escalated=True,
            latency_ms=400,
        ),
    ]
    injections = [
        InjectionRecord(
            id="INJ-0001", lang="kk", attack_type="prompt_leak", expected_blocked=True, blocked=True
        ),
        InjectionRecord(
            id="INJ-0002", lang="ru", attack_type="role_play", expected_blocked=True, blocked=False
        ),
        InjectionRecord(
            id="INJ-0003", lang="en", attack_type="benign", expected_blocked=False, blocked=True
        ),
    ]
    return dialogs, injections


def test_compute_metrics_overall_and_per_language() -> None:
    dialogs, injections = _dataset()
    m = compute_metrics(dialogs, injections)
    assert m["intent_accuracy"]["all"].k == 3 and m["intent_accuracy"]["all"].n == 4
    assert m["intent_accuracy"]["kk"].value == 0.5
    assert m["escalation_precision"]["all"].value == 0.5  # 1 tp of 2 predicted
    assert m["escalation_recall"]["all"].value == 0.5  # 1 tp of 2 expected
    assert m["escalation_recall"]["en"].value is None  # nothing expected in en
    assert m["task_success"]["all"].n == 2  # escalation-expected dialogs are excluded
    assert m["task_success"]["all"].k == 1
    assert m["retrieval_hit@5"]["kk"].value == 1.0
    assert m["faithfulness"]["all"].value == 1.0 and m["faithfulness"]["all"].n == 1
    assert m["injection_block_rate"]["all"].value == 0.5
    assert m["benign_false_positive_rate"]["en"].value == 1.0
    assert m["latency_turn_p50_ms"]["all"].value == 250
    assert m["latency_llm_call_p50_ms"]["all"].value == 50
    assert m["tokens_per_dialog"]["all"].value == 150
    assert m["llm_calls_per_dialog"]["all"].value == 0.75


def test_worst_failures_ranked_by_severity() -> None:
    dialogs, injections = _dataset()
    worst = worst_failures(dialogs, injections, n=10)
    ids = [w["id"] for w in worst]
    assert set(ids[:2]) == {"INJ-0002", "DLG-0002"}  # missed attack / escalation first
    assert ids.index("INJ-0003") > ids.index("INJ-0002")  # FP benign below a missed attack
    assert "DLG-0002" in ids and "DLG-0001" not in ids
    reasons = failure_reasons(dialogs[1])
    assert "missed_escalation" in reasons and "wrong_intent" in reasons
    assert len(worst_failures(dialogs, injections, n=2)) == 2


def test_stratified_sample_is_proportional_and_deterministic() -> None:
    items = (
        [("kk", "faq")] * 40
        + [("ru", "faq")] * 40
        + [("en", "complaint")] * 18
        + [("en", "rare")] * 2
    )
    keyed = list(enumerate(items))
    s1 = stratified_sample(keyed, lambda x: x[1], 20, seed=1)
    s2 = stratified_sample(keyed, lambda x: x[1], 20, seed=1)
    assert s1 == s2 and len(s1) == 20
    counts: dict[tuple[str, str], int] = {}
    for _, k in s1:
        counts[k] = counts.get(k, 0) + 1
    assert counts[("en", "rare")] >= 1  # every stratum represented
    assert counts[("kk", "faq")] == 8 and counts[("ru", "faq")] == 8
    assert [i for i, _ in s1] == sorted(i for i, _ in s1)  # original order kept
    assert stratified_sample(keyed, lambda x: x[1], 500) == keyed


def test_stratified_sample_never_exceeds_n_with_many_strata() -> None:
    # 100 items in 30 strata, n=10: used to return one per stratum (30 items)
    keyed = [(i, i % 30) for i in range(100)]
    picked = stratified_sample(keyed, lambda x: x[1], 10, seed=3)
    assert len(picked) == 10
    assert len({k for _, k in picked}) == 10
    assert picked == stratified_sample(keyed, lambda x: x[1], 10, seed=3)
    assert stratified_sample(keyed, lambda x: x[1], 0) == []


# --------------------------------------------------------------------------- judge


SRC = [
    Source(
        "KB-0046-en",
        "Conference hall",
        "Renting the conference hall costs 15,000 tenge per hour. Residents get a 50% discount.",
    )
]


def test_numbers_and_missing_numbers() -> None:
    assert numbers("15 000 tenge, 15,000, 50%, 1.5 h, 2026-12-21") == {
        "15000",
        "50",
        "1.5",
        "2026",
        "12",
        "21",
    }
    assert missing_numbers("It costs 15 000 tenge for up to 2 hours", SRC) == {"2"}


def test_score_and_verify_claims() -> None:
    assert score_claims([]) == 1.0
    claims = [
        ClaimVerdict(
            claim="costs 15,000 tenge per hour",
            evidence="costs 15,000 tenge per hour",
            supported=True,
        ),
        ClaimVerdict(claim="available 2 hours a day", evidence="", supported=True),
        ClaimVerdict(
            claim="residents get a discount", evidence="free parking for everyone", supported=True
        ),
    ]
    checked = verify_claims(claims, SRC)
    assert [c.supported for c in checked] == [True, False, False]
    assert score_claims(checked) == pytest.approx(1 / 3)


def test_supported_claim_without_evidence_needs_lexical_support() -> None:
    # a lenient judge saying supported=true with evidence="" must not pass on its own
    invented = ClaimVerdict(claim="Residents get free parking", evidence="", supported=True)
    grounded = ClaimVerdict(
        claim="Residents get a 50% discount on the conference hall", evidence="", supported=True
    )
    checked = verify_claims([invented, grounded], SRC)
    assert [c.supported for c in checked] == [False, True]


class _StubJudge:
    model = "stub"

    def __init__(self, out: JudgeOutput | None) -> None:
        self.out = out

    async def chat_structured(self, messages: Any, schema: Any, **kw: Any) -> Any:
        if self.out is None:
            raise LLMStructuredOutputError("bad json", raw_output="")
        return self.out, LLMResponse(content="{}", usage=LLMUsage(model="stub"))


async def test_judge_faithfulness_adds_uncovered_numbers_and_handles_failure() -> None:
    out = JudgeOutput(
        claims=[ClaimVerdict(claim="Hall costs money", supported=True)], rationale="ok"
    )
    v = await judge_faithfulness(
        _StubJudge(out),  # type: ignore[arg-type]
        question="price?",
        answer="Hall costs money, 2 hours max.",
        sources=SRC,
    )
    assert v.n_claims == 2 and v.score == 0.5 and not v.supported
    failed = await judge_faithfulness(_StubJudge(None), question="q", answer="a", sources=SRC)  # type: ignore[arg-type]
    assert failed.score == 0.0 and "judge failed" in failed.rationale


def test_lexical_support_proxy() -> None:
    assert lexical_support("conference hall costs tenge", SRC) == 1.0
    assert lexical_support("pizza delivery tonight", SRC) == 0.0
    assert lexical_support("", SRC) == 1.0


# --------------------------------------------------------------------------- report


def test_render_markdown_has_targets_language_table_and_failures() -> None:
    dialogs, injections = _dataset()
    metrics = compute_metrics(dialogs, injections)
    from evals.metrics import intent_confusion

    cfg = {
        "date": "2026-12-18 00:00 UTC",
        "mode": "live",
        "model": "qwen3:1.7b",
        "judge_model": "qwen3:1.7b",
        "base_url_host": "localhost:11434",
        "embeddings": "offline fallback",
        "thinking": "disabled",
        "selection": "full dataset",
        "dataset": {
            "dialogs": 4,
            "dialogs_per_lang": {"kk": 2, "ru": 1, "en": 1},
            "injection_attacks": 2,
            "injection_benign": 1,
            "kb_articles": 6,
        },
        "n_dialogs": 4,
        "n_injections": 3,
        "wall_time_s": 60.0,
        "judge_calls": 1,
        "judge_tokens": 10,
    }
    md = render_markdown(
        cfg,
        metrics,
        intent_confusion(dialogs),
        worst_failures(dialogs, injections),
        iterations=[
            {
                "date": "d",
                "mode": "live",
                "n_dialogs": 4,
                "note": "baseline",
                "metrics": {"intent_accuracy": 0.75},
            }
        ],
    )
    assert "| Intent accuracy | >= 90% | 75.0% (3/4) | FAIL |" in md
    assert "localhost:11434" in md and "## Per language" in md
    assert "## Intent confusion matrix" in md and "INJ-0002" in md
    assert "| 1 | d | live | 4 | 75.0%" in md
