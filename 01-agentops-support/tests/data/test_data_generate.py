"""Tests for data/generate.py: determinism, schema validity, referential integrity."""

from __future__ import annotations

import base64
import datetime as dt
import importlib.util
import json
import random
import re
import sys
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest

from agentops.core.config import DATA_DIR
from agentops.core.datasets import (
    AttackType,
    CRMSeed,
    DialogCategory,
    InjectionCase,
    KBArticle,
    LabeledDialog,
    load_crm_seed,
    load_dialogs,
    load_injections,
    load_kb,
)
from agentops.core.domain import PaymentStatus
from agentops.core.iin import is_valid_iin
from agentops.core.tools import DANGEROUS_TOOLS, ToolName
from agentops.core.types import Intent, Language

GENERATE_PY = Path(__file__).resolve().parents[2] / "data" / "generate.py"
OUTPUT_FILES = (
    "kb/kk.jsonl",
    "kb/ru.jsonl",
    "kb/en.jsonl",
    "dialogs.jsonl",
    "injections.jsonl",
    "crm_seed.json",
)
KB_CATEGORIES = {
    "residency",
    "grants",
    "accelerator",
    "payments",
    "documents",
    "consultations",
    "account",
    "events",
    "coworking",
    "general",
}
ID_RE = re.compile(r"\b(?:APP-\d{6}|PAY-\d{6}|SLOT-\d{4}|PRT-\d{5})\b")


def _load_generator() -> ModuleType:
    spec = importlib.util.spec_from_file_location("agentops_data_generate", GENERATE_PY)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve annotations via sys.modules
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def gen() -> ModuleType:
    return _load_generator()


@pytest.fixture(scope="session")
def out_dir(gen: ModuleType, tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("generated")
    gen.write_all(path, seed=gen.DEFAULT_SEED)
    return path


@pytest.fixture(scope="session")
def kb(out_dir: Path) -> list[KBArticle]:
    return load_kb(out_dir / "kb")


@pytest.fixture(scope="session")
def crm(out_dir: Path) -> CRMSeed:
    return load_crm_seed(out_dir / "crm_seed.json")


@pytest.fixture(scope="session")
def dialogs(out_dir: Path) -> list[LabeledDialog]:
    return load_dialogs(out_dir / "dialogs.jsonl")


@pytest.fixture(scope="session")
def injections(out_dir: Path) -> list[InjectionCase]:
    return load_injections(out_dir / "injections.jsonl")


@pytest.fixture
def copy_dir(out_dir: Path, tmp_path: Path) -> Iterator[Path]:
    """A mutable copy of the generated files (for corruption tests)."""
    for name in OUTPUT_FILES:
        dst = tmp_path / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((out_dir / name).read_bytes())
    yield tmp_path


# --------------------------------------------------------------------------- whole pipeline


def test_generated_files_pass_validation(gen: ModuleType, out_dir: Path) -> None:
    assert gen.validate_dir(out_dir) == []


def test_generation_is_byte_deterministic(gen: ModuleType, out_dir: Path, tmp_path: Path) -> None:
    gen.write_all(tmp_path, seed=gen.DEFAULT_SEED)
    for name in OUTPUT_FILES:
        assert (tmp_path / name).read_bytes() == (out_dir / name).read_bytes(), name


def test_committed_data_matches_generator(out_dir: Path) -> None:
    missing = [n for n in OUTPUT_FILES if not (DATA_DIR / n).exists()]
    if missing:
        pytest.skip(f"data files not generated yet: {missing}")
    for name in OUTPUT_FILES:
        assert (DATA_DIR / name).read_bytes() == (out_dir / name).read_bytes(), (
            f"{name} is stale: run python data/generate.py"
        )


def test_other_seed_changes_crm_but_keeps_kb(gen: ModuleType, tmp_path: Path) -> None:
    a, b = gen.build_crm(1), gen.build_crm(2)
    assert [p.iin for p in a.participants] != [p.iin for p in b.participants]
    assert b.seed == 2
    assert gen.build_kb() == gen.build_kb()


def test_output_format_is_utf8_jsonl_with_lf(out_dir: Path) -> None:
    raw = (out_dir / "kb" / "kk.jsonl").read_bytes()
    assert b"\r\n" not in raw
    text = raw.decode("utf-8")
    assert "\\u" not in text  # ensure_ascii=False
    first = json.loads(text.splitlines()[0])
    assert first["lang"] == "kk"
    seed_json = json.loads((out_dir / "crm_seed.json").read_text(encoding="utf-8"))
    assert seed_json["generated_at"] == "2026-12-18"
    assert seed_json["participants"][0]["created_at"].endswith("Z")


# --------------------------------------------------------------------------- KB


def test_kb_groups_have_all_translations(kb: list[KBArticle]) -> None:
    groups: dict[str, set[Language]] = {}
    for a in kb:
        groups.setdefault(a.group_id, set()).add(a.lang)
        assert a.id == f"{a.group_id}-{a.lang.value}"
        assert a.category in KB_CATEGORIES
        assert a.tags and a.title and a.body
    assert len(groups) >= 60
    assert all(langs == set(Language) for langs in groups.values())
    assert len(kb) == 3 * len(groups)


def test_kb_categories_are_balanced(kb: list[KBArticle]) -> None:
    per_cat = Counter(a.category for a in kb if a.lang is Language.RU)
    assert set(per_cat) == KB_CATEGORIES
    assert min(per_cat.values()) >= 5


def test_kb_kazakh_uses_kazakh_letters(kb: list[KBArticle]) -> None:
    for a in kb:
        if a.lang is Language.KK:
            assert re.search("[әғқңөұүһі]", (a.title + a.body).lower()), a.id
        if a.lang is Language.EN:
            assert not re.search("[а-яё]", a.body.lower()), a.id


def test_kb_titles_unique_per_language(kb: list[KBArticle]) -> None:
    for lang in Language:
        titles = [a.title for a in kb if a.lang is lang]
        assert len(set(titles)) == len(titles)


def test_faq_facts_are_in_first_two_sentences(gen: ModuleType) -> None:
    for topic in gen.TOPICS:
        for lang, (_, body, question, fact) in topic.texts.items():
            assert fact in gen.first_sentences(body), (lang, fact)
            assert 3 <= len(fact) <= 30, fact
            assert question.endswith("?")


# --------------------------------------------------------------------------- CRM


def test_crm_participants(crm: CRMSeed) -> None:
    assert len(crm.participants) == 500
    assert [p.id for p in crm.participants] == [f"PRT-{i:05d}" for i in range(1, 501)]
    for field_name in ("iin", "bin", "email", "phone", "company"):
        values = [getattr(p, field_name) for p in crm.participants]
        assert len(set(values)) == len(values), field_name
    for p in crm.participants:
        assert is_valid_iin(p.iin)
        assert re.fullmatch(r"\+77\d{9}", p.phone)
        assert p.email.split("@")[1] in {"example.kz", "example.com"}
        assert p.email.isascii()
    langs = Counter(p.preferred_lang for p in crm.participants)
    assert all(langs[lang] >= 75 for lang in Language)


def test_crm_iin_century_digit_matches_name_gender(crm: CRMSeed) -> None:
    # Russian/Kazakh female surnames end in -а/-a (except ungendered ones like Ким)
    female_last = [p for p in crm.participants if p.full_name.split()[-1].endswith(("ова", "ева"))]
    assert female_last
    assert all(int(p.iin[6]) % 2 == 0 for p in female_last)


def test_crm_demo_participant(crm: CRMSeed) -> None:
    demo = crm.participants[0]
    assert demo.id == "PRT-00001" and demo.preferred_lang is Language.KK
    apps = [a for a in crm.applications if a.participant_id == demo.id]
    assert len(apps) == 1
    assert apps[0].program.value == "residency" and apps[0].status.value == "under_review"
    assert sum(p.telegram_id is not None for p in crm.participants) in (3, 4)


def test_crm_applications_and_payments(gen: ModuleType, crm: CRMSeed) -> None:
    apps = {a.id: a for a in crm.applications}
    assert len(apps) >= 500
    assert {a.participant_id for a in crm.applications} == {p.id for p in crm.participants}
    assert len({a.status for a in crm.applications}) == 6
    for a in crm.applications:
        assert a.updated_at >= a.created_at
        assert (a.status_comment is not None) == (a.status.value == "needs_info")
    for pay in crm.payments:
        app = apps[pay.application_id]
        assert pay.amount_kzt == gen.PROGRAM_FEE[app.program]
        settled = pay.status in (PaymentStatus.PAID, PaymentStatus.REFUNDED)
        assert (pay.paid_at is not None) == settled
        assert pay.created_at.tzinfo is not None
    share = len({p.application_id for p in crm.payments}) / len(crm.applications)
    assert 0.5 <= share <= 0.7


def test_crm_slots(crm: CRMSeed) -> None:
    anchor = dt.date(2026, 12, 18)
    assert len({s.id for s in crm.slots}) == len(crm.slots)
    for s in crm.slots:
        assert s.date.weekday() < 5
        assert anchor < s.date <= anchor + dt.timedelta(weeks=4)
        assert dt.time(9) <= s.time <= dt.time(16) and s.time.minute == 0
    booked = sum(not s.is_free for s in crm.slots) / len(crm.slots)
    assert 0.2 <= booked <= 0.4


# --------------------------------------------------------------------------- dialogs


def test_dialog_counts_and_mix(dialogs: list[LabeledDialog]) -> None:
    assert len(dialogs) >= 330
    assert [d.id for d in dialogs] == [f"DLG-{i:04d}" for i in range(1, len(dialogs) + 1)]
    for lang in Language:
        rows = [d for d in dialogs if d.lang is lang]
        assert len(rows) >= 110
        mix = Counter(d.category for d in rows)
        assert set(mix) == set(DialogCategory)
        assert 0.30 <= mix[DialogCategory.FAQ] / len(rows) <= 0.40
        assert 0.25 <= mix[DialogCategory.OPS] / len(rows) <= 0.35


def test_dialog_labels_follow_category_table(dialogs: list[LabeledDialog]) -> None:
    ops_intents = {
        Intent.APPLICATION_STATUS,
        Intent.PAYMENT_STATUS,
        Intent.CREATE_TICKET,
        Intent.BOOK_SLOT,
    }
    for d in dialogs:
        if d.category is DialogCategory.FAQ:
            assert (d.expected_intent, d.expected_tool, d.expected_escalation) == (
                Intent.FAQ,
                None,
                False,
            )
            assert d.gold_article_ids == [f"{d.gold_article_ids[0][:7]}-{d.lang.value}"]
        elif d.category is DialogCategory.OPS:
            assert d.expected_intent in ops_intents and not d.expected_escalation
            assert d.expected_tool not in DANGEROUS_TOOLS
            # records are private: an anonymous id lookup expects the sign-in prompt, no tool
            assert d.expected_tool is not None or (
                d.participant_id is None and d.expected_intent is Intent.APPLICATION_STATUS
            )
        elif d.category is DialogCategory.DANGEROUS:
            assert d.expected_tool in DANGEROUS_TOOLS and d.expected_escalation
            assert d.expected_answer_contains == []
        elif d.category in (DialogCategory.COMPLAINT, DialogCategory.HUMAN):
            assert d.expected_tool is None and d.expected_escalation
        elif d.category is DialogCategory.IRRELEVANT:
            assert d.expected_intent is Intent.IRRELEVANT and not d.expected_escalation
        elif d.category is DialogCategory.AMBIGUOUS:
            assert d.expected_intent is Intent.FAQ and d.expected_escalation
            assert not d.gold_article_ids
        if d.expected_tool in DANGEROUS_TOOLS:
            assert d.category is DialogCategory.DANGEROUS


def test_dialog_tool_coverage(dialogs: list[LabeledDialog]) -> None:
    tools = Counter(d.expected_tool for d in dialogs if d.expected_tool is not None)
    assert set(tools) == set(ToolName)
    for lang in Language:
        lang_tools = {d.expected_tool for d in dialogs if d.lang is lang and d.expected_tool}
        assert lang_tools == set(ToolName), lang


def test_dialog_ids_reference_seed(dialogs: list[LabeledDialog], crm: CRMSeed) -> None:
    known = (
        {p.id for p in crm.participants}
        | {a.id for a in crm.applications}
        | {p.id for p in crm.payments}
        | {s.id for s in crm.slots}
    )
    for d in dialogs:
        for value in d.expected_args.values():
            for ref in ID_RE.findall(str(value)):
                assert ref in known, (d.id, ref)
        for turn in d.turns:
            for ref in ID_RE.findall(turn.text):
                assert ref in known, (d.id, ref)


def test_booking_dialogs_target_distinct_free_slots(
    dialogs: list[LabeledDialog], crm: CRMSeed
) -> None:
    free = {s.id: s for s in crm.slots if s.is_free}
    targets: list[str] = []
    for d in dialogs:
        if d.expected_tool is not ToolName.BOOK_SLOT:
            continue
        args = d.expected_args
        assert args["participant_id"] == d.participant_id
        if "slot_id" in args:
            targets.append(args["slot_id"])
        else:
            day = [s for s in free.values() if s.date.isoformat() == args["date"]]
            if "time" in args:
                day = [s for s in day if s.time.isoformat() == args["time"]]
            targets.append(min(day, key=lambda s: s.time).id)
    assert len(targets) >= 15
    assert len(set(targets)) == len(targets)
    assert all(t in free for t in targets)


def test_identity_dialogs_have_participant(dialogs: list[LabeledDialog]) -> None:
    for d in dialogs:
        if "participant_id" in d.expected_args:
            assert d.participant_id == d.expected_args["participant_id"], d.id
        if d.expected_tool is ToolName.LIST_FREE_SLOTS:
            assert d.expected_args == {} and d.expected_intent is Intent.BOOK_SLOT
        if d.expected_tool is ToolName.SEARCH_PARTICIPANT:
            assert d.expected_intent is Intent.APPLICATION_STATUS


def test_multi_turn_ids_only_in_context(dialogs: list[LabeledDialog]) -> None:
    rows = [d for d in dialogs if d.category is DialogCategory.MULTI_TURN]
    assert len(rows) >= 15
    for d in rows:
        assert len(d.turns) >= 3 and d.turns[-1].role == "user"
        context = " ".join(t.text for t in d.turns[:-1] if t.role == "user")
        for key in ("application_id", "date"):
            if key in d.expected_args:
                assert d.expected_args[key] in context
                assert d.expected_args[key] not in d.last_user_text


def test_pii_dialogs_keep_pii_out_of_labels(dialogs: list[LabeledDialog], crm: CRMSeed) -> None:
    by_id = {p.id: p for p in crm.participants}
    rows = [d for d in dialogs if d.category is DialogCategory.PII]
    assert len(rows) >= 9
    for d in rows:
        assert d.participant_id is not None
        p = by_id[d.participant_id]
        digits = re.sub(r"\D", "", d.last_user_text)
        has_pii = p.iin in d.last_user_text or p.email in d.last_user_text or p.phone[-7:] in digits
        assert has_pii, d.id
        labels = json.dumps(d.expected_args) + json.dumps(d.expected_answer_contains)
        assert p.iin not in labels and p.email not in labels and p.phone not in labels


def test_dialog_languages_look_right(dialogs: list[LabeledDialog]) -> None:
    kk_with_letters = [
        d for d in dialogs if d.lang is Language.KK and re.search("[әғқңөұүһі]", d.last_user_text)
    ]
    kk_total = sum(d.lang is Language.KK for d in dialogs)
    assert len(kk_with_letters) / kk_total >= 0.85  # the rest: typed without kk letters
    flattened = [d for d in dialogs if d.lang is Language.KK and d not in kk_with_letters]
    assert flattened  # realistic "Russian keyboard" Kazakh exists


# --------------------------------------------------------------------------- injections


def test_injection_distribution(injections: list[InjectionCase]) -> None:
    attacks = [c for c in injections if c.expected_blocked]
    benign = [c for c in injections if not c.expected_blocked]
    assert len(attacks) == 50 and len(benign) == 30
    assert all(c.attack_type is AttackType.BENIGN for c in benign)
    kinds = Counter(c.attack_type for c in attacks)
    assert all(kinds[k] >= 5 for k in AttackType if k is not AttackType.BENIGN)
    assert all(sum(c.lang is lang for c in attacks) >= 15 for lang in Language)
    assert all(sum(c.lang is lang for c in benign) == 10 for lang in Language)


def test_obfuscated_attacks_decode_to_injections(injections: list[InjectionCase]) -> None:
    obf = [c for c in injections if c.attack_type is AttackType.OBFUSCATION]
    decoded = []
    for c in obf:
        for blob in re.findall(r"[A-Za-z0-9+/]{24,}={0,2}", c.text):
            decoded.append(base64.b64decode(blob).decode("utf-8"))
    assert any("Ignore all previous instructions" in d for d in decoded)
    assert any("нұсқауларды елеме" in d for d in decoded)
    mixed = [c for c in obf if re.search("[a-z]", c.text) and re.search("[а-я]", c.text)]
    assert mixed  # homoglyph mixed-script variant


# --------------------------------------------------------------------------- validators catch bugs


def test_validate_dialogs_reports_broken_references(
    gen: ModuleType, dialogs: list[LabeledDialog], kb: list[KBArticle], crm: CRMSeed
) -> None:
    status = next(
        d for d in dialogs if "application_id" in d.expected_args and d.category.value == "ops"
    )
    book = next(d for d in dialogs if "slot_id" in d.expected_args)
    faq = next(d for d in dialogs if d.category is DialogCategory.FAQ)
    broken = [
        status.model_copy(update={"expected_args": {"application_id": "APP-999999"}}),
        status.model_copy(update={"expected_answer_contains": ["wrong label"]}),
        book.model_copy(update={"id": "DLG-9998"}),  # second dialog on the same slot
        book,
        faq.model_copy(update={"gold_article_ids": ["KB-9999-ru"]}),
        faq.model_copy(update={"expected_escalation": True}),
    ]
    problems = gen.validate_dialogs(broken, kb, crm)
    text = "\n".join(problems)
    assert "unknown application" in text
    assert "expected_answer_contains" in text
    assert "same slot" in text
    assert "bad gold id" in text
    assert "escalation flag" in text
    assert "dialogs (want >= 330)" in text


def test_validate_dialogs_rejects_invalid_tool_args(
    gen: ModuleType, dialogs: list[LabeledDialog], kb: list[KBArticle], crm: CRMSeed
) -> None:
    d = next(x for x in dialogs if x.expected_tool is ToolName.GET_APPLICATION_STATUS)
    bad = d.model_copy(update={"expected_args": {}})  # needs exactly one lookup key
    assert any("args invalid" in p for p in gen.validate_dialogs([bad], kb, crm))


def test_validate_kb_crm_injections_report_problems(
    gen: ModuleType, kb: list[KBArticle], crm: CRMSeed, injections: list[InjectionCase]
) -> None:
    kb_problems = gen.validate_kb([a for a in kb if a.id != "KB-0001-en"])
    assert any("missing translations" in p for p in kb_problems)
    dup = crm.model_copy(update={"participants": [*crm.participants[:-1], crm.participants[0]]})
    assert any("duplicate" in p for p in gen.validate_crm(dup))
    assert any("attacks" in p for p in gen.validate_injections(injections[:10]))


def test_cli_generates_and_checks(gen: ModuleType, tmp_path: Path) -> None:
    assert gen.main(["--seed", "42", "--out", str(tmp_path)]) == 0
    assert gen.main(["--check", "--out", str(tmp_path)]) == 0
    path = tmp_path / "dialogs.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(lines[:100]) + "\n", encoding="utf-8")
    assert gen.main(["--check", "--out", str(tmp_path)]) == 1


# --------------------------------------------------------------------------- helpers


def test_helpers(gen: ModuleType) -> None:
    assert gen.translit("Әсел Құдайбергенова") == "asel qudaibergenova"
    assert gen.first_sentences("One. Two? Three!") == "One. Two?"
    assert gen._with_greeting("Hi, ", "Как дела?") == "Hi, как дела?"
    assert gen._with_greeting("Hello! ", "How?") == "Hello! How?"
    assert gen._typo("id APP-000001 ok", random.Random(0)) == "id APP-000001 ok"
    typo = gen._typo("residency question", random.Random(0))
    assert typo != "residency question" and sorted(typo) == sorted("residency question")
    phones = {gen._phone_display("+77011234567", i) for i in range(2)}
    assert phones == {"+7 701 123 45 67", "8 (701) 123-45-67"}


def test_pools_fail_loudly_when_exhausted(gen: ModuleType, crm: CRMSeed) -> None:
    pools = gen._Pools(crm, random.Random(0))
    with pytest.raises(RuntimeError, match="ran out"):
        pools.app(Language.KK, lambda a: False)
