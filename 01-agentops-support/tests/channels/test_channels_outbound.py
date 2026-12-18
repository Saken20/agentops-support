from __future__ import annotations

from collections.abc import AsyncIterator

import pytest

from agentops.channels.outbound import ChannelMessenger, telegram_chat_id
from agentops.core.config import Settings
from agentops.core.protocols import OutboundMessenger
from agentops.core.types import Channel
from tests.api.fakes import FakeBot, TestEnv, build_test_env


@pytest.fixture
async def env(settings: Settings) -> AsyncIterator[TestEnv]:
    e = await build_test_env(settings)
    yield e
    await e.container.aclose()


@pytest.mark.parametrize(
    ("cid", "expected"),
    [("tg:123", 123), ("tg:-100200", -100200), ("web:1", None), ("tg:", None), ("tg:abc", None)],
)
def test_telegram_chat_id(cid: str, expected: int | None) -> None:
    assert telegram_chat_id(cid) == expected


async def test_web_message_is_logged_for_polling(env: TestEnv) -> None:
    messenger = env.container.messenger
    assert isinstance(messenger, OutboundMessenger)
    await messenger.send(conversation_id="web:1", channel=Channel.WEB, text="hi", operator="op")
    (msg,) = await env.store.list_operator_messages("web:1")
    assert msg.text == "hi" and msg.operator == "op" and msg.channel is Channel.WEB
    assert env.bot.sent == []


async def test_telegram_message_goes_to_bot_and_log(env: TestEnv) -> None:
    await env.container.messenger.send(conversation_id="tg:42", channel=Channel.TELEGRAM, text="hi")
    assert env.bot.sent == [(42, "hi")]
    assert len(await env.store.list_operator_messages("tg:42")) == 1


async def test_empty_text_is_never_sent(env: TestEnv) -> None:
    await env.container.messenger.send(conversation_id="tg:42", channel=Channel.TELEGRAM, text=" ")
    assert env.bot.sent == []
    assert await env.store.list_operator_messages("tg:42") == []


async def test_telegram_without_bot_or_bad_id_is_logged_only(env: TestEnv) -> None:
    no_bot = ChannelMessenger(env.store)
    await no_bot.send(conversation_id="tg:1", channel=Channel.TELEGRAM, text="x")
    bot = FakeBot()
    bad_id = ChannelMessenger(env.store, bot=bot)
    await bad_id.send(conversation_id="web:1", channel=Channel.TELEGRAM, text="y")
    assert bot.sent == []
    assert len(await env.store.list_operator_messages("tg:1")) == 1


class _FailingBot:
    async def send_message(self, chat_id: int, text: str) -> None:
        raise ConnectionError("telegram down")


async def test_telegram_outage_does_not_raise(env: TestEnv) -> None:
    messenger = ChannelMessenger(env.store, bot=_FailingBot())
    await messenger.send(conversation_id="tg:7", channel=Channel.TELEGRAM, text="hi")
    # still recorded, so the operator sees it and the audit trail is complete
    assert len(await env.store.list_operator_messages("tg:7")) == 1


async def test_long_telegram_message_is_split(env: TestEnv) -> None:
    text = "\n".join(["x" * 100] * 60)  # ~6k chars > Telegram's 4096 limit
    await env.container.messenger.send(conversation_id="tg:9", channel=Channel.TELEGRAM, text=text)
    assert len(env.bot.sent) == 2
    assert all(len(chunk) <= 4096 for _, chunk in env.bot.sent)
    assert "".join(chunk for _, chunk in env.bot.sent) == text
