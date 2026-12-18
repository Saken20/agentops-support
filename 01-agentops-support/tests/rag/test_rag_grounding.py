"""Grounded FAQ prompt, 'not found' path and citation resolution."""

from __future__ import annotations

import re

import pytest

from agentops.core.types import Language, Message, RetrievedChunk, Role
from agentops.rag.grounding import (
    NOT_FOUND,
    build_grounded_prompt,
    faq_system_prompt,
    format_sources,
    resolve_citations,
)


def _chunk(article_id: str, relevance: float, text: str = "Body. Second.") -> RetrievedChunk:
    group, lang = article_id.rsplit("-", 1)
    return RetrievedChunk(
        article_id=article_id,
        group_id=group,
        lang=Language(lang),
        title=f"Title {article_id}",
        text=text,
        score=relevance / 10,
        relevance=relevance,
    )


def test_not_found_messages_exist_for_every_language() -> None:
    assert set(NOT_FOUND) == set(Language)
    assert all(text.strip() for text in NOT_FOUND.values())


def test_format_sources_numbered_and_parseable() -> None:
    text = format_sources([_chunk("KB-0001-ru", 0.5), _chunk("KB-0002-ru", 0.4)])
    assert text.startswith("Source 1:\n[KB-0001-ru] Title KB-0001-ru\nBody. Second.")
    assert "Source 2:\n[KB-0002-ru]" in text
    # the offline FakeLLM rule parses "[<id>] title\nbody" blocks
    ids = re.findall(r"^\[(KB-\d{4}-\w{2})\] ", text, flags=re.M)
    assert ids == ["KB-0001-ru", "KB-0002-ru"]


def test_format_sources_truncates_long_bodies() -> None:
    text = format_sources([_chunk("KB-0001-en", 0.5, text="x" * 50)], max_chars=10)
    assert text.endswith("x" * 10 + "…")


@pytest.mark.parametrize("chunks", [[], [_chunk("KB-0001-kk", 0.1)]])
def test_not_found_path(chunks: list[RetrievedChunk]) -> None:
    prompt = build_grounded_prompt("сұрақ", chunks, Language.KK, min_relevance=0.2)
    assert prompt.found is False
    assert prompt.messages == [] and prompt.sources == []
    assert prompt.not_found_answer == NOT_FOUND[Language.KK]


def test_grounded_prompt_keeps_only_relevant_sources() -> None:
    chunks = [_chunk("KB-0001-ru", 0.6), _chunk("KB-0003-ru", 0.05), _chunk("KB-0002-ru", 0.3)]
    prompt = build_grounded_prompt("Как стать резидентом?", chunks, Language.RU, min_relevance=0.2)
    assert prompt.found is True
    assert prompt.top_relevance == pytest.approx(0.6)
    assert [c.article_id for c in prompt.sources] == ["KB-0001-ru", "KB-0002-ru"]
    system, user = prompt.messages
    assert system.role is Role.SYSTEM and "Russian" in system.content
    assert user.role is Role.USER
    assert user.content.endswith("Question: Как стать резидентом?")
    assert "[KB-0003-ru]" not in user.content


def test_grounded_prompt_with_summary_history_and_cap() -> None:
    chunks = [_chunk(f"KB-000{i}-en", 0.5) for i in range(1, 5)]
    history = [Message(role=Role.USER, content="hi"), Message(role=Role.ASSISTANT, content="yo")]
    prompt = build_grounded_prompt(
        "q", chunks, Language.EN, min_relevance=0.2, max_sources=2, summary="s", history=history
    )
    assert len(prompt.sources) == 2
    roles = [m.role for m in prompt.messages]
    assert roles == [Role.SYSTEM, Role.SYSTEM, Role.USER, Role.ASSISTANT, Role.USER]
    assert prompt.messages[1].content == "Conversation summary: s"


def test_system_prompt_names_the_reply_language() -> None:
    assert "Kazakh" in faq_system_prompt(Language.KK)
    assert "KB-0009-en" in faq_system_prompt(Language.EN, "KB-0009-en")
    assert '"cited_article_ids"' in faq_system_prompt(Language.RU)


def test_resolve_citations_filters_unknown_and_dedupes() -> None:
    chunks = [_chunk("KB-0001-ru", 0.6), _chunk("KB-0002-ru", 0.4)]
    cites, fell_back = resolve_citations(
        ["KB-0002-ru", "[KB-0002-ru]", "KB-9999-ru", "KB-0001-ru"], chunks
    )
    assert fell_back is False
    assert [c.article_id for c in cites] == ["KB-0002-ru", "KB-0001-ru"]
    assert cites[0].title == "Title KB-0002-ru" and cites[0].lang is Language.RU


def test_resolve_citations_maps_translation_ids_to_shown_chunk() -> None:
    cites, fell_back = resolve_citations(["KB-0001-kk"], [_chunk("KB-0001-ru", 0.6)])
    assert not fell_back
    assert [c.article_id for c in cites] == ["KB-0001-ru"]


def test_resolve_citations_falls_back_to_top_chunk() -> None:
    chunks = [_chunk("KB-0001-en", 0.6), _chunk("KB-0002-en", 0.4)]
    cites, fell_back = resolve_citations(["made-up"], chunks)
    assert fell_back is True
    assert [c.article_id for c in cites] == ["KB-0001-en"]
    assert resolve_citations([], []) == ([], False)
