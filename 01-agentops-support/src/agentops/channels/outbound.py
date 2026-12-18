"""Delivery of operator messages back to the user's channel."""

from __future__ import annotations

from typing import Any, Protocol

from agentops.core.logging import get_logger
from agentops.core.types import Channel
from agentops.panel.schemas import OperatorMessage

log = get_logger(__name__)

TELEGRAM_MAX_LEN = 4096


class OperatorMessageLog(Protocol):
    """Subset of ``EscalationStore`` the messenger needs."""

    async def add_operator_message(
        self, conversation_id: str, channel: Channel, text: str, operator: str | None = None
    ) -> OperatorMessage: ...


class TelegramSender(Protocol):
    """Subset of ``aiogram.Bot`` used for outbound messages."""

    async def send_message(self, chat_id: int, text: str) -> Any: ...


def telegram_chat_id(conversation_id: str) -> int | None:
    """``"tg:<chat_id>"`` -> chat id; None for other conversation ids."""
    prefix, _, rest = conversation_id.partition(":")
    if prefix != "tg" or not rest:
        return None
    try:
        return int(rest)
    except ValueError:
        return None


def split_message(text: str, limit: int = TELEGRAM_MAX_LEN) -> list[str]:
    """Split on line boundaries so each chunk fits Telegram's message limit."""
    chunks: list[str] = []
    current = ""
    for line in text.splitlines(keepends=True):
        while len(line) > limit:
            if current:
                chunks.append(current)
                current = ""
            chunks.append(line[:limit])
            line = line[limit:]
        if len(current) + len(line) > limit:
            chunks.append(current)
            current = ""
        current += line
    if current:
        chunks.append(current)
    return [c for c in chunks if c.strip()]


class ChannelMessenger:
    """Implements ``OutboundMessenger``.

    Every message is logged in ``operator_messages`` (the web widget polls it, and it doubles
    as an audit trail); telegram conversations are additionally pushed through the bot.
    """

    def __init__(self, log_store: OperatorMessageLog, *, bot: TelegramSender | None = None) -> None:
        self._store = log_store
        self.bot = bot

    async def send(
        self,
        *,
        conversation_id: str,
        channel: Channel,
        text: str,
        operator: str | None = None,
    ) -> None:
        if not text.strip():
            return  # adapters never send empty answers (handoff turns)
        await self._store.add_operator_message(conversation_id, channel, text, operator)
        if channel is Channel.TELEGRAM:
            chat_id = telegram_chat_id(conversation_id)
            if chat_id is None or self.bot is None:
                log.warning(
                    "telegram_delivery_skipped",
                    conversation_id=conversation_id,
                    has_bot=self.bot is not None,
                )
                return
            try:
                for chunk in split_message(text):
                    await self.bot.send_message(chat_id, chunk)
            except Exception as exc:
                # message is already in operator_messages; a Telegram outage must not
                # break the operator workflow (status change, memory append)
                log.error(
                    "telegram_delivery_failed",
                    conversation_id=conversation_id,
                    error=type(exc).__name__,
                )
                return
        log.info("operator_message_sent", conversation_id=conversation_id, channel=channel.value)
