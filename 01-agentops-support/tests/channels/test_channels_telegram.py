from __future__ import annotations

import datetime as dt
from collections.abc import AsyncGenerator
from typing import Any

import pytest
from aiogram import Bot
from aiogram.client.session.base import BaseSession
from aiogram.methods import SendMessage, TelegramMethod
from aiogram.types import Chat, Update, User
from aiogram.types import Message as TgMessage

from agentops.channels import telegram as tg
from agentops.channels.texts import TELEGRAM_START
from agentops.core.config import Settings
from agentops.core.types import Channel, IncomingMessage, Language, ToolResult, TurnResult
from tests.api.fakes import FakeCRM


class RecordingSession(BaseSession):
    """aiogram session that never touches the network."""

    def __init__(self) -> None:
        super().__init__()
        self.requests: list[TelegramMethod[Any]] = []

    async def close(self) -> None:
        return None

    async def make_request(
        self,
        bot: Bot,
        method: TelegramMethod[Any],
        timeout: int | None = None,  # noqa: ASYNC109 - signature fixed by aiogram BaseSession
    ) -> Any:
        self.requests.append(method)
        assert isinstance(method, SendMessage)
        return TgMessage(
            message_id=len(self.requests),
            date=dt.datetime.now(dt.UTC),
            chat=Chat(id=int(method.chat_id or 0), type="private"),
            text=method.text,
        )

    async def stream_content(
        self,
        url: str,
        headers: dict[str, Any] | None = None,
        timeout: int = 30,  # noqa: ASYNC109 - signature fixed by aiogram BaseSession
        chunk_size: int = 65536,
        raise_for_status: bool = True,
    ) -> AsyncGenerator[bytes, None]:
        yield b""


class EchoHandler:
    def __init__(self, answer: str = "Жауап") -> None:
        self.answer = answer
        self.seen: list[IncomingMessage] = []

    async def handle(self, message: IncomingMessage) -> TurnResult:
        self.seen.append(message)
        return TurnResult(
            conversation_id=message.conversation_id, answer=self.answer, language=Language.KK
        )


def _update(text: str, *, user_id: int = 1001, chat_id: int = 555, lang: str = "kk") -> Update:
    return Update(
        update_id=1,
        message=TgMessage(
            message_id=1,
            date=dt.datetime.now(dt.UTC),
            chat=Chat(id=chat_id, type="private"),
            from_user=User(id=user_id, is_bot=False, first_name="Test", language_code=lang),
            text=text,
        ),
    )


def _crm() -> FakeCRM:
    return FakeCRM({"search_participant": {"items": [{"id": "PRT-00001", "company": "Q"}]}})


@pytest.mark.parametrize(
    ("code", "expected"),
    [("kk", Language.KK), ("ru", Language.RU), ("en-US", Language.EN), ("de", None), (None, None)],
)
def test_language_from_code(code: str | None, expected: Language | None) -> None:
    assert tg.language_from_code(code) == expected


def test_split_message() -> None:
    assert tg.split_message("short") == ["short"]
    text = "\n".join(["a" * 30] * 10)
    chunks = tg.split_message(text, limit=100)
    assert all(len(c) <= 100 for c in chunks) and "".join(chunks) == text
    long_line = tg.split_message("x" * 250, limit=100)
    assert [len(c) for c in long_line] == [100, 100, 50]
    assert tg.split_message("ab\n" + "x" * 150, limit=100) == ["ab\n", "x" * 100, "x" * 50]
    assert tg.split_message("   ") == []


async def test_resolver_caches_hits_and_misses() -> None:
    crm = _crm()
    resolver = tg.ParticipantResolver(crm)
    assert await resolver.resolve(1001) == "PRT-00001"
    assert await resolver.resolve(1001) == "PRT-00001"
    assert len(crm.calls) == 1
    assert crm.calls[0].args == {"query": "tg:1001"}

    empty = FakeCRM({"search_participant": {"items": []}})
    miss = tg.ParticipantResolver(empty)
    assert await miss.resolve(7) is None
    assert await miss.resolve(7) is None
    assert len(empty.calls) == 1
    assert await tg.ParticipantResolver(None).resolve(1) is None


async def test_resolver_does_not_cache_transport_errors() -> None:
    crm = FakeCRM(
        {
            "search_participant": ToolResult(
                call_id="x", name="search_participant", ok=False, error_code="transport"
            )
        }
    )
    resolver = tg.ParticipantResolver(crm)
    assert await resolver.resolve(1) is None
    assert await resolver.resolve(1) is None
    assert len(crm.calls) == 2


async def test_handle_text_builds_incoming_message() -> None:
    handler = EchoHandler()
    chunks = await tg.handle_text(
        handler,
        tg.ParticipantResolver(_crm()),
        chat_id=555,
        user_id=1001,
        text="Өтінімім қандай күйде?",
        language_code="kk",
    )
    assert chunks == ["Жауап"]
    (msg,) = handler.seen
    assert msg.conversation_id == "tg:555" and msg.channel is Channel.TELEGRAM
    assert msg.participant_id == "PRT-00001" and msg.user_id == "1001"
    assert msg.language_hint is Language.KK


async def test_handle_text_handoff_sends_nothing() -> None:
    chunks = await tg.handle_text(
        EchoHandler(answer=""), tg.ParticipantResolver(None), chat_id=1, user_id=None, text="hi"
    )
    assert chunks == []


async def test_dispatcher_end_to_end() -> None:
    handler = EchoHandler()
    dp = tg.build_dispatcher(handler, crm=_crm())
    session = RecordingSession()
    bot = Bot(token="42:TEST-TOKEN", session=session)

    await dp.feed_update(bot, _update("/start", lang="en"))
    await dp.feed_update(bot, _update("Сәлем, өтінім туралы"))

    texts = [m.text for m in session.requests if isinstance(m, SendMessage)]
    assert texts == [TELEGRAM_START[Language.EN], "Жауап"]
    assert [m.chat_id for m in session.requests if isinstance(m, SendMessage)] == [555, 555]
    assert handler.seen[0].participant_id == "PRT-00001"


async def test_run_bot_without_token_is_disabled_not_crashing(settings: Settings) -> None:
    assert settings.telegram_bot_token is None
    await tg.run_bot(settings)  # returns cleanly: compose does not restart-loop it
