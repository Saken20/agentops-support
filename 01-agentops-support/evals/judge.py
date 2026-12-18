"""FAQ faithfulness: claim-level LLM-as-judge plus a lexical proxy for offline runs.

The judge splits the answer into atomic factual claims, labels each one as supported or not
by the cited KB articles and quotes its evidence. The score is the supported share, computed
here with two deterministic checks on top, because small judges are lenient: a "supported"
claim whose evidence quote is not in the sources, or any number in the answer that the
sources do not contain, counts as unsupported.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

from agentops.core.errors import LLMError
from agentops.core.protocols import LLMClient

MAX_CLAIMS = 8

JUDGE_SYSTEM = """You are a strict fact-checker for a customer-support assistant.
You get SOURCES (knowledge-base articles) and an ANSWER that was written from them.
The texts may be in Kazakh, Russian or English.

Steps:
1. Split the ANSWER into atomic factual claims (at most 8). A claim is one checkable
   statement: a number, deadline, amount, document, condition, step or rule.
   Greetings, apologies, offers of further help and questions are NOT claims; skip them.
2. For each claim copy into "evidence" the exact sentence from the SOURCES that states it
   ("" if there is none). Set "supported": true only if that evidence states the claim
   explicitly (paraphrase and translation are fine). If the claim adds a number, date,
   condition or step that is not in the SOURCES, drops a condition (e.g. a discount that
   applies only to some people), or contradicts them, it is false. No outside knowledge.
3. "rationale": one short sentence naming the unsupported claim(s), or "all supported".

Respond ONLY with JSON:
{"claims": [{"claim": "<claim>", "evidence": "<source sentence>", "supported": true}],
 "rationale": "<one sentence>"}"""

JUDGE_USER = """SOURCES:
{sources}

QUESTION: {question}

ANSWER: {answer}"""


class ClaimVerdict(BaseModel):
    model_config = ConfigDict(extra="ignore")

    claim: str
    evidence: str = ""
    supported: bool


class JudgeOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    claims: list[ClaimVerdict] = Field(default_factory=list)
    rationale: str = ""


class FaithfulnessVerdict(BaseModel):
    score: float = Field(ge=0.0, le=1.0)
    supported: bool
    rationale: str = ""
    n_claims: int = 0


@dataclass(frozen=True)
class Source:
    article_id: str
    title: str
    body: str


def score_claims(claims: Sequence[ClaimVerdict]) -> float:
    """Supported share; an answer with no factual claims asserts nothing false -> 1.0."""
    claims = list(claims)
    if not claims:
        return 1.0
    return sum(1 for c in claims if c.supported) / len(claims)


# 15000 / 15 000 / 15,000 / 1.5 ; dates and times split into their parts
_NUM = re.compile(r"\d+(?:[ ,\u00a0\u202f]\d{3})*(?:\.\d+)?")
_EVIDENCE_MIN = 0.6  # share of evidence word stems that must occur in the sources


def numbers(text: str) -> set[str]:
    """Numbers with thousands separators removed: "15 000" / "15,000" -> "15000"."""
    return {re.sub(r"[ ,\u00a0\u202f]", "", m.group(0)) for m in _NUM.finditer(text)}


def missing_numbers(answer: str, sources: Sequence[Source]) -> set[str]:
    corpus = " ".join(f"{s.title} {s.body}" for s in sources)
    have = numbers(corpus)
    return {n for n in numbers(answer) if n not in have}


def verify_claims(claims: Sequence[ClaimVerdict], sources: Sequence[Source]) -> list[ClaimVerdict]:
    """Demote 'supported' claims whose evidence (or, without evidence, the claim itself) is
    not in the sources or whose numbers are absent."""
    corpus_nums = numbers(" ".join(f"{s.title} {s.body}" for s in sources))
    out: list[ClaimVerdict] = []
    for c in list(claims)[:MAX_CLAIMS]:
        ok = c.supported
        if ok and not numbers(c.claim) <= corpus_nums:
            ok = False
        # no quote: the claim itself must then be lexically present in the sources
        quote = c.evidence.strip() or c.claim
        if ok and lexical_support(quote, sources) < _EVIDENCE_MIN:
            ok = False
        out.append(c.model_copy(update={"supported": ok}))
    return out


def format_sources(sources: Sequence[Source]) -> str:
    return "\n\n".join(f"[{s.article_id}] {s.title}\n{s.body}" for s in sources)


async def judge_faithfulness(
    llm: LLMClient, *, question: str, answer: str, sources: Sequence[Source]
) -> FaithfulnessVerdict:
    messages = [
        {"role": "system", "content": JUDGE_SYSTEM},
        {
            "role": "user",
            "content": JUDGE_USER.format(
                sources=format_sources(sources), question=question, answer=answer
            ),
        },
    ]
    try:
        out, _ = await llm.chat_structured(messages, JudgeOutput, retries=1, tag="judge")
    except LLMError as exc:
        return FaithfulnessVerdict(
            score=0.0, supported=False, rationale=f"judge failed: {str(exc)[:120]}"
        )
    claims = verify_claims(out.claims, sources)
    demoted = sum(1 for a, b in zip(out.claims, claims, strict=False) if a.supported != b.supported)
    covered = set().union(*(numbers(c.claim) for c in claims)) if claims else set()
    extra = sorted(missing_numbers(answer, sources) - covered)
    claims += [ClaimVerdict(claim=f"number {n}", supported=False) for n in extra]
    score = score_claims(claims)
    notes = [out.rationale.strip()[:200] or ("no claims" if not claims else "")]
    if demoted or extra:
        notes.append(f"checks: {demoted} demoted, numbers not in sources {extra}")
    return FaithfulnessVerdict(
        score=score,
        supported=score >= 1.0,
        rationale="; ".join(n for n in notes if n),
        n_claims=len(claims),
    )


# --------------------------------------------------------------------------- offline proxy

_WORD = re.compile(r"[^\W_]{3,}", re.UNICODE)
_STEM = 5  # crude stemming that works for kk/ru inflections and en plurals


def lexical_support(answer: str, sources: Sequence[Source]) -> float:
    """Share of the answer's word stems present in the sources (proxy, not a judge)."""
    words = {w.casefold()[:_STEM] for w in _WORD.findall(answer)}
    if not words:
        return 1.0
    corpus = " ".join(f"{s.title} {s.body}" for s in sources).casefold()
    return sum(1 for w in words if w in corpus) / len(words)


__all__ = [
    "JUDGE_SYSTEM",
    "ClaimVerdict",
    "FaithfulnessVerdict",
    "JudgeOutput",
    "Source",
    "judge_faithfulness",
    "lexical_support",
    "missing_numbers",
    "numbers",
    "score_claims",
    "verify_claims",
]
