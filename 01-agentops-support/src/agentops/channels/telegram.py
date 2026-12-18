"""Telegram adapter (aiogram 3) over the shared ConversationHandler.

Run: ``python -m agentops.channels.telegram`` (needs TELEGRAM_BOT_TOKEN).
conversation_id = ``tg:<chat_id>``; the CRM participant is resolved once per Telegram user
via the MCP ``search_participant`` tool (``tg:<user_id>`` query), else the user is anonymous.
"""

from __future__ import annotations

import asyncio

from aiogram import Bot, Dispatcher, F, Router
from aiogram.filters import CommandStart
from aiogram.types import Message as TgMessage

from agentops.channels.outbound import TELEGRAM_MAX_LEN, split_message
from agentops.channels.texts import TELEGRAM_START
from agentops.core.config import Settings, get_settings
from agentops.core.logging import get_logger
from agentops.core.protocols import ConversationHandler, CRMToolClient
from agentops.core.tools import ToolName
from agentops.core.types import Channel, IncomingMessage, Language, ToolCall

log = get_logger(__name__)

__all__ = [
    "TELEGRAM_MAX_LEN",
    "ParticipantResolver",
    "build_dispatcher",
    "handle_text",
    "language_from_code",
    "run_bot",
    "split_message",
]


def language_from_code(code: str | None) -> Language | None:
    """Telegram ``language_code`` ("ru", "kk", "en-US") -> Language when supported."""
    if not code:
        return None
    base = code.split("-")[0].lower()
    try:
        return Language(base)
    except ValueError:
        return None


class ParticipantResolver:
    """Telegram user id -> CRM participant id, cached (including misses)."""

    def __init__(self, crm: CRMToolClient | None) -> None:
        self.crm = crm
        self._cache: dict[int, str | None] = {}

    async def resolve(self, user_id: int) -> str | None:
        if self.crm is None:
            return None
        if user_id in self._cache:
            return self._cache[user_id]
        participant_id: str | None = None
        result = await self.crm.call_tool(
            ToolCall(name=ToolName.SEARCH_PARTICIPANT.value, args={"query": f"tg:{user_id}"})
        )
        if result.ok and isinstance(result.data, dict):
            items = result.data.get("items") or []
            if items and isinstance(items[0], dict):
                participant_id = items[0].get("id")
        elif not result.ok:
            # transport hiccup: answer anonymously now, retry on the next message
            log.warning("participant_lookup_failed", error_code=result.error_code)
            return None
        self._cache[user_id] = participant_id
        return participant_id


async def handle_text(
    handler: ConversationHandler,
    resolver: ParticipantResolver,
    *,
    chat_id: int,
    user_id: int | None,
    text: str,
    language_code: str | None = None,
) -> list[str]:
    """Run one turn; returns the chunks to send (empty for handoff turns)."""
    participant_id = await resolver.resolve(user_id) if user_id is not None else None
    result = await handler.handle(
        IncomingMessage(
            conversation_id=f"tg:{chat_id}",
            text=text,
            channel=Channel.TELEGRAM,
            user_id=str(user_id) if user_id is not None else None,
            participant_id=participant_id,
            language_hint=language_from_code(language_code),
        )
    )
    if not result.answer:
        return []  # operator owns the dialog, never send an empty message
    return split_message(result.answer)


def build_dispatcher(
    handler: ConversationHandler, *, crm: CRMToolClient | None = None
) -> Dispatcher:
    resolver = ParticipantResolver(crm)
    router = Router(name="agentops")

    @router.message(CommandStart())
    async def on_start(message: TgMessage) -> None:
        user = message.from_user
        lang = language_from_code(user.language_code if user else None) or Language.RU
        await message.answer(TELEGRAM_START[lang])

    @router.message(F.text)
    async def on_text(message: TgMessage) -> None:
        user = message.from_user
        chunks = await handle_text(
            handler,
            resolver,
            chat_id=message.chat.id,
            user_id=user.id if user else None,
            text=message.text or "",
            language_code=user.language_code if user else None,
        )
        for chunk in chunks:
            await message.answer(chunk)

    dp = Dispatcher()
    dp.include_router(router)
    dp["participant_resolver"] = resolver
    return dp


async def run_bot(settings: Settings | None = None) -> None:
    """Long-polling bot sharing the API's container wiring."""
    from agentops.api.container import AppContainer

    s = settings or get_settings()
    if s.telegram_bot_token is None:
        # a default compose service: no token means the channel is simply off (exit 0)
        log.warning("telegram_disabled", reason="TELEGRAM_BOT_TOKEN not set")
        return
    bot = Bot(token=s.telegram_bot_token.get_secret_value())
    async with await AppContainer.create(s, telegram_bot=bot) as container:
        dp = build_dispatcher(container.service, crm=container.crm)
        log.info("telegram_bot_started")
        try:
            await dp.start_polling(bot)
        finally:
            await bot.session.close()


def main() -> None:  # pragma: no cover - needs a real bot token
    asyncio.run(run_bot())


if __name__ == "__main__":  # pragma: no cover
    main()
