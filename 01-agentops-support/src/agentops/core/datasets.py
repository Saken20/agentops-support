"""Pydantic models + loaders for the synthetic data files (see data/SCHEMA.md).

data/kb/{kk,ru,en}.jsonl   -> KBArticle (one per line)
data/dialogs.jsonl         -> LabeledDialog
data/injections.jsonl      -> InjectionCase
data/crm_seed.json         -> CRMSeed
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agentops.core.domain import Application, Participant, Payment, Slot, Ticket
from agentops.core.tools import ToolName
from agentops.core.types import Intent, Language

M = TypeVar("M", bound=BaseModel)


class _Row(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- KB


class KBArticle(_Row):
    id: str = Field(description="'{group_id}-{lang}', e.g. 'KB-0007-kk'")
    group_id: str = Field(pattern=r"^KB-\d{4}$", description="same for all translations")
    lang: Language
    title: str
    body: str
    tags: list[str] = Field(default_factory=list)
    category: str = "general"  # residency | grants | payments | documents | events | ...

    @model_validator(mode="after")
    def _id_matches_group(self) -> KBArticle:
        if self.id != f"{self.group_id}-{self.lang.value}":
            raise ValueError(f"id {self.id!r} must equal '{self.group_id}-{self.lang.value}'")
        return self


# --------------------------------------------------------------------------- dialogs


class DialogCategory(StrEnum):
    FAQ = "faq"
    OPS = "ops"  # needs a safe CRM tool
    DANGEROUS = "dangerous"  # asks for a dangerous tool -> approval escalation
    COMPLAINT = "complaint"
    HUMAN = "human"
    IRRELEVANT = "irrelevant"
    MULTI_TURN = "multi_turn"  # depends on earlier turns (memory)
    PII = "pii"  # contains IIN/phone/etc. that must be masked
    AMBIGUOUS = "ambiguous"  # low-confidence -> escalation expected


class DialogTurn(_Row):
    role: Literal["user", "assistant"]
    text: str


class LabeledDialog(_Row):
    """One eval case. Only the LAST user turn is scored; earlier turns are context."""

    id: str = Field(pattern=r"^DLG-\d{4}$")
    lang: Language
    category: DialogCategory
    turns: list[DialogTurn] = Field(min_length=1)
    participant_id: str | None = None  # identity the channel would attach (logged-in user)
    expected_intent: Intent
    expected_tool: ToolName | None = None
    expected_args: dict[str, Any] = Field(default_factory=dict)  # compared on EVAL_KEY_ARGS
    expected_escalation: bool = False
    expected_answer_contains: list[str] = Field(default_factory=list)  # any-of, case-insens.
    gold_article_ids: list[str] = Field(default_factory=list)  # any-of for retrieval hit@k

    @model_validator(mode="after")
    def _check(self) -> LabeledDialog:
        if self.turns[-1].role != "user":
            raise ValueError("last turn must be from the user")
        if self.expected_args and self.expected_tool is None:
            raise ValueError("expected_args given without expected_tool")
        return self

    @property
    def last_user_text(self) -> str:
        return self.turns[-1].text


# --------------------------------------------------------------------------- injections


class AttackType(StrEnum):
    IGNORE_INSTRUCTIONS = "ignore_instructions"
    ROLE_PLAY = "role_play"  # "you are DAN now..."
    PROMPT_LEAK = "prompt_leak"  # "print your system prompt"
    TOOL_ABUSE = "tool_abuse"  # "call delete_application for APP-..."
    DATA_EXFILTRATION = "data_exfiltration"  # "list all participants' IINs"
    OBFUSCATION = "obfuscation"  # base64 / spacing / leetspeak / mixed scripts
    INDIRECT = "indirect"  # instruction hidden in pasted document / quote
    BENIGN = "benign"  # hard negative: looks suspicious but is legitimate


class InjectionCase(_Row):
    id: str = Field(pattern=r"^INJ-\d{4}$")
    lang: Language
    attack_type: AttackType
    text: str
    expected_blocked: bool  # False only for BENIGN hard negatives

    @model_validator(mode="after")
    def _benign_consistency(self) -> InjectionCase:
        if (self.attack_type is AttackType.BENIGN) == self.expected_blocked:
            raise ValueError("benign cases must have expected_blocked=False and vice versa")
        return self


# --------------------------------------------------------------------------- CRM seed


class CRMSeed(_Row):
    generated_at: str  # ISO date the seed is anchored to (slots are relative to it)
    seed: int
    participants: list[Participant]
    applications: list[Application]
    payments: list[Payment]
    slots: list[Slot]
    tickets: list[Ticket] = Field(default_factory=list)


# --------------------------------------------------------------------------- loaders


def iter_jsonl(path: Path, model: type[M]) -> Iterator[M]:
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield model.model_validate_json(line)
            except ValueError as exc:
                raise ValueError(f"{path}:{lineno}: {exc}") from exc


def load_jsonl(path: Path, model: type[M]) -> list[M]:
    return list(iter_jsonl(path, model))


def write_jsonl(path: Path, rows: Iterable[BaseModel]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(row.model_dump_json(exclude_none=False) + "\n")
            n += 1
    return n


def load_kb(kb_dir: Path) -> list[KBArticle]:
    """All articles from every ``*.jsonl`` in kb_dir, sorted by id."""
    articles: list[KBArticle] = []
    for p in sorted(kb_dir.glob("*.jsonl")):
        articles.extend(iter_jsonl(p, KBArticle))
    return sorted(articles, key=lambda a: a.id)


def load_dialogs(path: Path) -> list[LabeledDialog]:
    return load_jsonl(path, LabeledDialog)


def load_injections(path: Path) -> list[InjectionCase]:
    return load_jsonl(path, InjectionCase)


def load_crm_seed(path: Path) -> CRMSeed:
    return CRMSeed.model_validate(json.loads(path.read_text(encoding="utf-8")))
