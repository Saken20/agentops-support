"""KB loading helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentops.core.datasets import KBArticle, write_jsonl
from agentops.rag.kb import article_text, content_hash, index_text, load_kb_dir


def test_load_kb_dir_reads_all_files(tmp_path: Path, sample_kb: list[KBArticle]) -> None:
    for lang in ("kk", "ru", "en"):
        write_jsonl(tmp_path / f"{lang}.jsonl", [a for a in sample_kb if a.lang.value == lang])
    loaded = load_kb_dir(tmp_path)
    assert [a.id for a in loaded] == sorted(a.id for a in sample_kb)


def test_load_kb_dir_missing_or_empty(tmp_path: Path) -> None:
    assert load_kb_dir(tmp_path / "nope") == []
    assert load_kb_dir(tmp_path) == []


def test_load_kb_dir_rejects_duplicate_ids(tmp_path: Path, sample_kb: list[KBArticle]) -> None:
    write_jsonl(tmp_path / "a.jsonl", sample_kb[:2])
    write_jsonl(tmp_path / "b.jsonl", sample_kb[:1])
    with pytest.raises(ValueError, match="KB-0001-ru"):
        load_kb_dir(tmp_path)


def test_texts_and_content_hash(sample_kb: list[KBArticle]) -> None:
    art = sample_kb[0]
    assert article_text(art).startswith(art.title + "\n")
    assert index_text(art).count(art.title) == 2
    assert content_hash(sample_kb) == content_hash(list(reversed(sample_kb)))
    edited = [sample_kb[0].model_copy(update={"body": "changed"}), *sample_kb[1:]]
    assert content_hash(edited) != content_hash(sample_kb)
