"""Memory stores: Redis (fakeredis) and in-memory implementations share one contract."""

from __future__ import annotations

from collections.abc import AsyncIterator

import fakeredis
import pytest

from agentops.core.config import Settings
from agentops.core.protocols import MemoryStore
from agentops.core.types import Message, Role
from agentops.memory import (
    MAX_MESSAGES,
    InMemoryMemoryStore,
    RedisMemoryStore,
    build_memory_store,
)


@pytest.fixture(params=["redis", "inmemory"])
async def store(request: pytest.FixtureRequest) -> AsyncIterator[MemoryStore]:
    if request.param == "redis":
        redis_store = RedisMemoryStore(fakeredis.FakeAsyncRedis(), window=3)
        yield redis_store
        await redis_store.aclose()
    else:
        yield InMemoryMemoryStore(window=3)


def msg(i: int, role: Role = Role.USER) -> Message:
    return Message(role=role, content=f"m{i}")


async def test_window_order_and_size(store: MemoryStore) -> None:
    for i in range(5):
        await store.append("c", msg(i, Role.USER if i % 2 == 0 else Role.ASSISTANT))
    window = await store.get_window("c")
    assert [m.content for m in window] == ["m2", "m3", "m4"]
    assert window[1].role is Role.ASSISTANT
    assert [m.content for m in await store.get_window("c", 2)] == ["m3", "m4"]
    assert await store.get_window("c", 0) == []
    assert await store.get_window("missing") == []
    assert await store.count("c") == 5
    assert await store.count("missing") == 0


async def test_summary_and_clear(store: MemoryStore) -> None:
    assert await store.get_summary("c") is None
    await store.set_summary("c", "Сводка: APP-000001")
    assert await store.get_summary("c") == "Сводка: APP-000001"
    await store.append("c", msg(1))
    await store.clear("c")
    assert await store.get_summary("c") is None
    assert await store.get_window("c") == []
    assert await store.count("c") == 0


async def test_conversations_are_isolated(store: MemoryStore) -> None:
    await store.append("a", msg(1))
    await store.append("b", msg(2))
    assert [m.content for m in await store.get_window("a")] == ["m1"]
    assert await store.count("b") == 1


async def test_list_is_capped_but_count_keeps_growing(store: MemoryStore) -> None:
    for i in range(MAX_MESSAGES + 5):
        await store.append("c", msg(i))
    assert await store.count("c") == MAX_MESSAGES + 5
    everything = await store.get_window("c", MAX_MESSAGES * 2)
    assert len(everything) == MAX_MESSAGES
    assert everything[0].content == "m5"


async def test_redis_layout_and_ttl() -> None:
    redis = fakeredis.FakeAsyncRedis()
    store = RedisMemoryStore(redis, window=5, ttl_s=60)
    message = Message(role=Role.USER, content="Сәлем", name="blocked")
    await store.append("cid", message)
    await store.set_summary("cid", "s")
    raw = await redis.lrange("agentops:conv:cid:messages", 0, -1)
    assert Message.model_validate_json(raw[0]) == message
    assert await redis.get("agentops:conv:cid:count") == b"1"
    assert 0 < await redis.ttl("agentops:conv:cid:messages") <= 60
    assert 0 < await redis.ttl("agentops:conv:cid:summary") <= 60


def test_build_memory_store(settings: Settings) -> None:
    fake = build_memory_store(settings)
    assert isinstance(fake, RedisMemoryStore)
    assert isinstance(fake.redis, fakeredis.FakeAsyncRedis)
    assert fake.window == settings.memory_window
    real = build_memory_store(
        settings.model_copy(
            update={"use_fake_redis": False, "redis_url": "redis://localhost:6399/0"}
        )
    )
    assert isinstance(real, RedisMemoryStore)
    assert not isinstance(real.redis, fakeredis.FakeAsyncRedis)  # lazy: no connection yet
    assert isinstance(build_memory_store(), MemoryStore)
