"""User-facing strings owned by the channel/service layer, in kk/ru/en."""

from __future__ import annotations

from agentops.core.types import Language

OPERATOR_JOINED: dict[Language, str] = {
    Language.KK: "Оператор диалогқа қосылды.",
    Language.RU: "К диалогу подключился оператор.",
    Language.EN: "An operator has joined the conversation.",
}

OPERATOR_LEFT: dict[Language, str] = {
    Language.KK: "Оператор диалогты аяқтады. Сұрақтарыңызға қайтадан ассистент жауап береді.",
    Language.RU: "Оператор завершил диалог. На ваши вопросы снова отвечает ассистент.",
    Language.EN: "The operator has closed the conversation. The assistant will answer again.",
}

REQUEST_DECLINED: dict[Language, str] = {
    Language.KK: "Кешіріңіз, оператор бұл сұрауды орындай алмайды.",
    Language.RU: "К сожалению, оператор не может выполнить этот запрос.",
    Language.EN: "Sorry, the operator cannot carry out this request.",
}

TELEGRAM_START: dict[Language, str] = {
    Language.KK: (
        "Сәлеметсіз бе! Мен технопарктің қолдау ассистентімін. "
        "Өтінім, төлем, кеңес жазылуы туралы сұраңыз немесе операторды шақырыңыз."
    ),
    Language.RU: (
        "Здравствуйте! Я ассистент поддержки технопарка. Спросите о заявке, оплате, "
        "записи на консультацию или попросите оператора."
    ),
    Language.EN: (
        "Hello! I am the tech park support assistant. Ask about your application, payment, "
        "consultation booking, or ask for an operator."
    ),
}

TOOL_DONE: dict[Language, str] = {
    Language.KK: "Орындалды",
    Language.RU: "Выполнено",
    Language.EN: "Done",
}

TOOL_FAILED: dict[Language, str] = {
    Language.KK: "Орындалмады",
    Language.RU: "Не выполнено",
    Language.EN: "Failed",
}
