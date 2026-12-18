"""Knowledge-base loading and the text each index sees for an article."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path

from agentops.core.datasets import KBArticle, load_kb
from agentops.core.logging import get_logger
from agentops.core.types import Language

__all__ = ["article_text", "content_hash", "index_text", "load_kb_dir"]

log = get_logger(__name__)


def article_text(article: KBArticle) -> str:
    """Title + body: what dense embeddings and prompts use."""
    return f"{article.title}\n{article.body}"


def index_text(article: KBArticle) -> str:
    """BM25 text: the title is repeated so title matches outweigh body mentions."""
    tags = " ".join(article.tags)
    return f"{article.title}\n{article.title}\n{article.body}\n{tags}"


def content_hash(articles: Sequence[KBArticle]) -> str:
    """Stable sha256 over ids + content, order-independent (cache keys)."""
    h = hashlib.sha256()
    for art in sorted(articles, key=lambda a: a.id):
        h.update(art.model_dump_json().encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def load_kb_dir(kb_dir: Path) -> list[KBArticle]:
    """Load every ``*.jsonl`` in ``kb_dir``; a missing/empty dir yields an empty KB.

    Raises ValueError on duplicate article ids (two files defining the same translation).
    """
    if not kb_dir.is_dir():
        log.warning("rag_kb_dir_missing", kb_dir=str(kb_dir))
        return []
    articles = load_kb(kb_dir)
    dupes = sorted(i for i, n in Counter(a.id for a in articles).items() if n > 1)
    if dupes:
        raise ValueError(f"duplicate KB article ids in {kb_dir}: {', '.join(dupes)}")
    langs_by_group: dict[str, set[Language]] = defaultdict(set)
    for art in articles:
        langs_by_group[art.group_id].add(art.lang)
    partial = sorted(g for g, langs in langs_by_group.items() if len(langs) < len(Language))
    log.info(
        "rag_kb_loaded",
        articles=len(articles),
        groups=len(langs_by_group),
        partial_groups=len(partial),
    )
    return articles
