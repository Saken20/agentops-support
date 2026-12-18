"""Conversation memory: Redis-backed store (prod) and a dict-based store (tests).

Layout per conversation: a capped list of ``Message`` JSON, a rolling summary string and a
monotonically increasing message counter (drives re-summarisation).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import fakeredis
import redis.asyncio as aioredis

from agentops.core.config import Settings, get_settings
from agentops.core.protocols import MemoryStore
from agentops.core.types import Message

MAX_MESSAGES = 200  # hard cap per conversation; older context lives in the summary
DEFAULT_TTL_S = 7 * 86400


def _key(cid: str, part: str) -> str:
    return f"agentops:conv:{cid}:{part}"


def _text(value: Any) -> str:
    return value.decode("utf-8") if isinstance(value, bytes | bytearray) else str(value)


class RedisMemoryStore:
    """``MemoryStore`` over redis.asyncio (works with fakeredis.FakeAsyncRedis too)."""

    def __init__(self, redis: Any, *, window: int = 10, ttl_s: int = DEFAULT_TTL_S) -> None:
        # typed as Any: redis-py's async stubs mix sync/async return types
        self.redis: Any = redis
        self.window = window
        self.ttl_s = ttl_s

    async def append(self, conversation_id: str, message: Message) -> None:
        keys = [_key(conversation_id, p) for p in ("messages", "summary", "count")]
        async with self.redis.pipeline(transaction=True) as pipe:
            pipe.rpush(keys[0], message.model_dump_json())
            pipe.ltrim(keys[0], -MAX_MESSAGES, -1)
            pipe.incr(keys[2])
            for key in keys:
                pipe.expire(key, self.ttl_s)
            await pipe.execute()

    async def get_window(self, conversation_id: str, n: int | None = None) -> list[Message]:
        size = self.window if n is None else n
        if size <= 0:
            return []
        raw = await self.redis.lrange(_key(conversation_id, "messages"), -size, -1)
        return [Message.model_validate_json(_text(item)) for item in raw]

    async def get_summary(self, conversation_id: str) -> str | None:
        value = await self.redis.get(_key(conversation_id, "summary"))
        return _text(value) if value is not None else None

    async def set_summary(self, conversation_id: str, summary: str) -> None:
        await self.redis.set(_key(conversation_id, "summary"), summary, ex=self.ttl_s)

    async def count(self, conversation_id: str) -> int:
        value = await self.redis.get(_key(conversation_id, "count"))
        return int(_text(value)) if value is not None else 0

    async def clear(self, conversation_id: str) -> None:
        await self.redis.delete(
            *(_key(conversation_id, p) for p in ("messages", "summary", "count"))
        )

    async def aclose(self) -> None:
        await self.redis.aclose()


class InMemoryMemoryStore:
    """Process-local ``MemoryStore`` for unit tests and single-process demos."""

    def __init__(self, *, window: int = 10) -> None:
        self.window = window
        self._messages: dict[str, list[Message]] = defaultdict(list)
        self._summaries: dict[str, str] = {}
        self._counts: dict[str, int] = defaultdict(int)

    async def append(self, conversation_id: str, message: Message) -> None:
        msgs = self._messages[conversation_id]
        msgs.append(message)
        del msgs[:-MAX_MESSAGES]
        self._counts[conversation_id] += 1

    async def get_window(self, conversation_id: str, n: int | None = None) -> list[Message]:
        size = self.window if n is None else n
        if size <= 0:
            return []
        return list(self._messages.get(conversation_id, [])[-size:])

    async def get_summary(self, conversation_id: str) -> str | None:
        return self._summaries.get(conversation_id)

    async def set_summary(self, conversation_id: str, summary: str) -> None:
        self._summaries[conversation_id] = summary

    async def count(self, conversation_id: str) -> int:
        return self._counts.get(conversation_id, 0)

    async def clear(self, conversation_id: str) -> None:
        self._messages.pop(conversation_id, None)
        self._summaries.pop(conversation_id, None)
        self._counts.pop(conversation_id, None)


def build_memory_store(settings: Settings | None = None) -> MemoryStore:
    """Real Redis when ``REDIS_URL`` is set, else fakeredis (no docker needed)."""
    settings = settings or get_settings()
    client: Any
    if settings.use_fake_redis or settings.redis_url is None:
        client = fakeredis.FakeAsyncRedis()
    else:
        from_url: Any = aioredis.from_url  # untyped in redis-py stubs
        client = from_url(settings.redis_url)
    return RedisMemoryStore(client, window=settings.memory_window)
