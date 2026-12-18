"""Rolling LLM summary of long dialogs (keeps prompts short for small local models)."""

from __future__ import annotations

from collections.abc import Sequence

from agentops.core.config import Settings, get_settings
from agentops.core.errors import LLMError
from agentops.core.lang import detect_language
from agentops.core.logging import get_logger
from agentops.core.protocols import LLMClient, MemoryStore
from agentops.core.types import Language, Message, Role
from agentops.memory.store import MAX_MESSAGES

log = get_logger(__name__)

# Message.name of stored inputs that guardrails blocked; never replayed to an LLM
BLOCKED_MARK = "blocked"
PREVIOUS_SUMMARY_PREFIX = "Previous summary:"
SUMMARY_MAX_CHARS = 600

_LANG_NAMES = {Language.KK: "Kazakh", Language.RU: "Russian", Language.EN: "English"}

MEMORY_SUMMARY_SYSTEM = (
    "Summarise this support dialog for future context. Write in {language}. Keep the facts "
    "that matter later: what the user asked, ids (applications, payments, slots, tickets), "
    "dates, decisions and open questions. At most 5 short sentences. Do not add new facts."
)
SUMMARISE_NOW = "Write the updated summary now."


class ConversationSummarizer:
    """Implements ``core.protocols.Summarizer`` on top of any ``MemoryStore``."""

    def __init__(
        self, llm: LLMClient, store: MemoryStore, settings: Settings | None = None
    ) -> None:
        self.llm = llm
        self.store = store
        self.settings = settings or get_settings()
        # last summarised bucket (count // threshold) per conversation, process-local
        self._done: dict[str, int] = {}

    @property
    def threshold(self) -> int:
        return max(1, self.settings.memory_summary_threshold)

    async def maybe_summarize(self, conversation_id: str) -> str | None:
        count = await self.store.count(conversation_id)
        if count < self.threshold:
            return None
        bucket = count // self.threshold
        previous = await self.store.get_summary(conversation_id)
        done = self._done.get(conversation_id)
        if done is None and previous is not None:
            # restarted process: a summary exists, wait for the next boundary
            self._done[conversation_id] = bucket
            return None
        if done is not None and bucket <= done:
            return None

        since = count - done * self.threshold if done is not None else count
        window = await self.store.get_window(conversation_id, min(since, MAX_MESSAGES))
        summary = await self._summarize(window_texts(window), previous)
        if summary is None:
            return None
        await self.store.set_summary(conversation_id, summary)
        self._done[conversation_id] = bucket
        log.info("memory_summarized", conversation_id=conversation_id, messages=count)
        return summary

    async def _summarize(self, window: list[tuple[str, str]], previous: str | None) -> str | None:
        user_text = " ".join(c for r, c in window if r == Role.USER.value)
        lang, _ = detect_language(user_text or (previous or ""))
        messages: list[dict[str, str]] = [
            {
                "role": "system",
                "content": MEMORY_SUMMARY_SYSTEM.format(language=_LANG_NAMES[lang]),
            }
        ]
        if previous:
            messages.append({"role": "system", "content": f"{PREVIOUS_SUMMARY_PREFIX} {previous}"})
        messages.extend({"role": r, "content": c} for r, c in window)
        messages.append({"role": "user", "content": SUMMARISE_NOW})
        try:
            resp = await self.llm.chat(messages, tag="memory_summary", max_tokens=300)
        except LLMError as exc:
            log.warning("memory_summary_failed", error=str(exc)[:200])
            return None
        text = resp.content.strip()
        return text[:SUMMARY_MAX_CHARS] if text else None


def window_texts(messages: Sequence[Message]) -> list[tuple[str, str]]:
    """(role, content) pairs of user/assistant messages, without blocked inputs."""
    return [
        (m.role.value, m.content)
        for m in messages
        if m.role in (Role.USER, Role.ASSISTANT) and m.name != BLOCKED_MARK
    ]
