"""Operator panel UI labels in kk/ru/en (chosen via ``?ui=`` and remembered in a cookie)."""

from __future__ import annotations

from agentops.core.types import Language

UI_LANG_COOKIE = "ui_lang"

_LABELS: dict[str, dict[Language, str]] = {
    "title": {
        Language.KK: "Оператор панелі",
        Language.RU: "Панель оператора",
        Language.EN: "Operator panel",
    },
    "queue": {Language.KK: "Кезек", Language.RU: "Очередь", Language.EN: "Queue"},
    "training": {
        Language.KK: "Оқыту мысалдары",
        Language.RU: "Обучающие примеры",
        Language.EN: "Training examples",
    },
    "operator": {Language.KK: "Оператор", Language.RU: "Оператор", Language.EN: "Operator"},
    "blocked": {
        Language.KK: "Бұғатталды (prompt injection)",
        Language.RU: "Заблокировано (prompt injection)",
        Language.EN: "Blocked (prompt injection)",
    },
    "empty": {
        Language.KK: "Кезек бос",
        Language.RU: "Очередь пуста",
        Language.EN: "Queue is empty",
    },
    "created": {Language.KK: "Құрылды", Language.RU: "Создано", Language.EN: "Created"},
    "conversation": {Language.KK: "Диалог", Language.RU: "Диалог", Language.EN: "Conversation"},
    "reason": {Language.KK: "Себеп", Language.RU: "Причина", Language.EN: "Reason"},
    "status": {Language.KK: "Күйі", Language.RU: "Статус", Language.EN: "Status"},
    "language": {Language.KK: "Тіл", Language.RU: "Язык", Language.EN: "Language"},
    "intent": {Language.KK: "Ниет", Language.RU: "Интент", Language.EN: "Intent"},
    "summary": {
        Language.KK: "Қысқаша мазмұны",
        Language.RU: "Краткое содержание",
        Language.EN: "Summary",
    },
    "dialog": {Language.KK: "Хат алмасу", Language.RU: "Переписка", Language.EN: "Dialog"},
    "draft": {
        Language.KK: "Агент жобасы",
        Language.RU: "Черновик агента",
        Language.EN: "Agent draft",
    },
    "no_draft": {Language.KK: "Жоба жоқ", Language.RU: "Черновика нет", Language.EN: "No draft"},
    "pending_tools": {
        Language.KK: "Растауды күтетін әрекеттер",
        Language.RU: "Действия, ожидающие подтверждения",
        Language.EN: "Actions awaiting approval",
    },
    "approve": {
        Language.KK: "Мақұлдау және жіберу",
        Language.RU: "Одобрить и отправить",
        Language.EN: "Approve & send",
    },
    "edit_send": {
        Language.KK: "Түзетіп жіберу",
        Language.RU: "Исправить и отправить",
        Language.EN: "Edit & send",
    },
    "reject": {
        Language.KK: "Бас тарту (әрекетсіз)",
        Language.RU: "Отклонить (без действий)",
        Language.EN: "Reject (run nothing)",
    },
    "approve_hint": {
        Language.KK: "Әрекеттер тек «Мақұлдау» батырмасымен орындалады.",
        Language.RU: "Действия выполняются только кнопкой «Одобрить».",
        Language.EN: "Actions run only via Approve; Edit and Reject never run them.",
    },
    "take_over": {
        Language.KK: "Диалогты алу",
        Language.RU: "Взять диалог",
        Language.EN: "Take over",
    },
    "reply": {Language.KK: "Жауап беру", Language.RU: "Ответить", Language.EN: "Reply"},
    "close": {Language.KK: "Жабу", Language.RU: "Закрыть", Language.EN: "Close"},
    "back": {Language.KK: "Кезекке оралу", Language.RU: "К очереди", Language.EN: "Back to queue"},
    "trace": {Language.KK: "Трасса", Language.RU: "Трасса", Language.EN: "Trace"},
    "participant": {Language.KK: "Қатысушы", Language.RU: "Участник", Language.EN: "Participant"},
    "anonymous": {Language.KK: "анонимді", Language.RU: "аноним", Language.EN: "anonymous"},
    "confidence": {
        Language.KK: "Сенімділік",
        Language.RU: "Уверенность",
        Language.EN: "Confidence",
    },
    "all": {Language.KK: "Барлығы", Language.RU: "Все", Language.EN: "All"},
    "kind": {Language.KK: "Түрі", Language.RU: "Тип", Language.EN: "Kind"},
    "answer": {Language.KK: "Жауап", Language.RU: "Ответ", Language.EN: "Answer"},
    "user_message": {
        Language.KK: "Пайдаланушы хабарламасы",
        Language.RU: "Сообщение пользователя",
        Language.EN: "User message",
    },
    "done": {Language.KK: "Орындалды", Language.RU: "Готово", Language.EN: "Done"},
    "handoff_hint": {
        Language.KK: "Диалог сізде: ассистент үнсіз, пайдаланушы хабарламалары осында түседі.",
        Language.RU: "Диалог у вас: ассистент молчит, сообщения пользователя приходят сюда.",
        Language.EN: "You own this dialog: the assistant is silent, user messages arrive here.",
    },
}


def labels(lang: Language) -> dict[str, str]:
    return {key: by_lang[lang] for key, by_lang in _LABELS.items()}


def parse_ui_lang(value: str | None, default: Language = Language.RU) -> Language:
    try:
        return Language(value) if value else default
    except ValueError:
        return default
