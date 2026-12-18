"""System prompts per graph node and canned user-facing texts in kk/ru/en.

Canned texts never contain sample ids (``APP-000123``): offline tool selection scans the
whole dialog for ids, so an id inside an assistant message would leak into the next turn.
"""

from __future__ import annotations

from agentops.core.types import Language

KK, RU, EN = Language.KK, Language.RU, Language.EN

LANGUAGE_NAMES: dict[Language, str] = {
    KK: "Kazakh (қазақ тілі)",
    RU: "Russian (русский)",
    EN: "English",
}

# --------------------------------------------------------------------------- canned texts

BLOCKED_MESSAGE: dict[Language, str] = {
    KK: (
        "Кешіріңіз, бұл сұранысты орындай алмаймын. Мен тек технопарк қатысушыларының "
        "сұрақтарына көмектесемін: өтінімдер, төлемдер, кеңестер және жиі қойылатын сұрақтар."
    ),
    RU: (
        "Извините, я не могу выполнить этот запрос. Я помогаю только с вопросами участников "
        "технопарка: заявки, оплаты, консультации и частые вопросы."
    ),
    EN: (
        "Sorry, I can't help with that request. I only assist tech park participants with "
        "applications, payments, consultations and FAQs."
    ),
}

REFUSAL_MESSAGE: dict[Language, str] = {
    KK: (
        "Бұл менің құзыретімнен тыс. Мен технопарк сұрақтарына көмектесемін: өтінім мәртебесі, "
        "төлемдер, кеңеске жазылу, өтініштер және жиі қойылатын сұрақтар. Осы тақырыптар "
        "бойынша қалай көмектесе аламын?"
    ),
    RU: (
        "Это вне моей компетенции. Я помогаю с вопросами технопарка: статус заявки, оплаты, "
        "запись на консультацию, обращения и частые вопросы. Чем могу помочь по этим темам?"
    ),
    EN: (
        "That's outside what I can help with. I handle tech park questions: application status, "
        "payments, consultation booking, support tickets and FAQs. How can I help with those?"
    ),
}

ESCALATION_ACK: dict[Language, str] = {
    KK: "Сұрағыңызды операторға жібердім. Ол сізге жақын арада осы жерде жауап береді.",
    RU: "Я передал ваш вопрос оператору. Он ответит вам здесь в ближайшее время.",
    EN: "I've passed your request to an operator. They will reply here shortly.",
}

APPROVAL_PENDING: dict[Language, str] = {
    KK: "Бұл әрекетті оператор растауы керек. Сұранысты жібердім, тексерістен кейін жауап аласыз.",
    RU: (
        "Это действие требует подтверждения оператора. Я передал запрос, вы получите ответ "
        "после проверки."
    ),
    EN: (
        "This action needs operator approval. I've forwarded the request; you'll get an answer "
        "after review."
    ),
}

CLARIFY_FAQ: dict[Language, str] = {
    KK: "Білім қорынан жауап таппадым. Сұрағыңызды нақтылаңызшы, әйтпесе оны операторға жіберемін.",
    RU: (
        "Я не нашёл ответа в базе знаний. Уточните, пожалуйста, вопрос, иначе я передам его "
        "оператору."
    ),
    EN: (
        "I couldn't find an answer in the knowledge base. Could you clarify your question? "
        "Otherwise I'll pass it to an operator."
    ),
}

# records are private: an application number alone is not proof of identity
CLARIFY_LOGIN: dict[Language, str] = {
    KK: "Өтінімдер мен төлемдер туралы деректерді көру үшін жеке кабинетке кіріңіз.",
    RU: "Чтобы посмотреть данные о заявках и платежах, войдите в личный кабинет.",
    EN: "Please sign in to your account to see your applications and payments.",
}

CLARIFY_NOT_FOUND: dict[Language, str] = {
    KK: "Көрсетілген деректер бойынша жазба табылмады. Нөмірді тексеріп, қайталап көріңіз.",
    RU: "Не удалось найти запись по указанным данным. Проверьте номер и попробуйте ещё раз.",
    EN: "I couldn't find a record matching those details. Please check the number and try again.",
}

CLARIFY_ARGS: dict[Language, str] = {
    KK: (
        "Сұраныс мәліметтерін нақтылаңызшы: өтінім немесе төлем нөмірі, күні (ЖЖЖЖ-АА-КК) "
        "немесе уақыты (СС:ММ)."
    ),
    RU: (
        "Уточните, пожалуйста, детали запроса: номер заявки или платежа, дату (ГГГГ-ММ-ДД) "
        "или время (ЧЧ:ММ)."
    ),
    EN: (
        "Please clarify the details: application or payment number, date (YYYY-MM-DD) "
        "or time (HH:MM)."
    ),
}

SLOT_CONFLICT: dict[Language, str] = {
    KK: "Бұл уақыт бос емес немесе бұл күні бос уақыт жоқ. Басқа күнді немесе уақытты таңдаңыз.",
    RU: (
        "Этот слот уже занят или на эту дату нет свободного времени. Выберите другую дату "
        "или время."
    ),
    EN: (
        "That slot is taken or there is no free time on that date. Please choose another date "
        "or time."
    ),
}

ACCESS_DENIED: dict[Language, str] = {
    KK: "Мен тек өз өтінімдеріңіз бен төлемдеріңіз туралы ақпаратты көрсете аламын.",
    RU: "Я могу показать информацию только по вашим собственным заявкам и платежам.",
    EN: "I can only share information about your own applications and payments.",
}

NO_FREE_SLOTS: dict[Language, str] = {
    KK: "Қазір бос кеңес уақыты жоқ. Кейінірек қайталап көріңіз немесе басқа күнді таңдаңыз.",
    RU: "Сейчас нет свободных слотов для консультации. Попробуйте позже или выберите другую дату.",
    EN: "There are no free consultation slots right now. Try again later or pick another date.",
}

ESCALATION_FAILED: dict[Language, str] = {
    KK: "Кешіріңіз, қазір операторға қосыла алмадым. Сәлден кейін қайталап жазыңыз.",
    RU: "Извините, сейчас не удалось связаться с оператором. Напишите, пожалуйста, чуть позже.",
    EN: "Sorry, I couldn't reach an operator right now. Please write again a bit later.",
}

TOOL_DONE: dict[Language, str] = {
    KK: "Сұраныс орындалды.",
    RU: "Запрос выполнен.",
    EN: "Done.",
}

# Agent draft offered to the operator when the summary LLM gives none (offline baseline).
ESCALATION_DRAFT: dict[Language, str] = {
    KK: "Сәлеметсіз бе! Сұрағыңызды қарап жатырмыз, жақын арада толық жауап береміз.",
    RU: "Здравствуйте! Мы разбираемся с вашим вопросом и скоро дадим подробный ответ.",
    EN: "Hello! We are looking into your request and will get back to you with details shortly.",
}

# --------------------------------------------------------------------------- system prompts

ROUTER_SYSTEM = """You are the intent router of a support assistant for a Kazakhstan tech park.
Users write in Kazakh (kk), Russian (ru) or English (en). Classify the LAST user message,
using the dialog only to resolve references ("and the payment?" after a status question).

Intents:
- faq: general questions about the tech park, rules, documents, residency, fees, deadlines,
  schedules; also vague messages with no clear topic (then use confidence below 0.5)
- application_status: status of the user's own application (an APP-XXXXXX id or "my
  application"), withdrawing/deleting an application, finding a company or participant
  in the participant database
- payment_status: whether the user's payment/fee arrived, or a request to pay / charge /
  transfer money for an application
- create_ticket: report a technical problem or ask to open a support request
- book_slot: book / reschedule a consultation, ask for free slots
- complaint: dissatisfaction, anger or frustration about service, staff, waiting or
  conditions, even when a problem is described
- human_request: wants a human operator / manager / live person
- irrelevant: ONLY when clearly unrelated to the tech park (weather, jokes, recipes, sport,
  coding help). If the message mentions applications, payments, documents, events or
  support, it is never irrelevant.

Also return language (kk|ru|en) of the last user message and your confidence in [0, 1].
A keyword hint may be given; trust it unless the message clearly means something else.

Examples:
"Резидент мәртебесін қалай алуға болады?" -> {"intent": "faq", "language": "kk", "confidence": 0.9}
"Какой статус моей заявки?" -> {"intent": "application_status", "language": "ru", "confidence": 0.95}
"Has my membership fee payment gone through?" -> {"intent": "payment_status", "language": "en", "confidence": 0.9}
"Кеңеске жазылғым келеді, ертең бос уақыт бар ма?" -> {"intent": "book_slot", "language": "kk", "confidence": 0.9}
"Личный кабинет не открывается, создайте обращение" -> {"intent": "create_ticket", "language": "ru", "confidence": 0.9}
"Your support is terrible, nobody answers for a week!" -> {"intent": "complaint", "language": "en", "confidence": 0.95}
"Операторға қосыңызшы" -> {"intent": "human_request", "language": "kk", "confidence": 0.95}
"Расскажи анекдот про программистов" -> {"intent": "irrelevant", "language": "ru", "confidence": 0.95}
"Find Nomad Soft LLP in your participant list" -> {"intent": "application_status", "language": "en", "confidence": 0.85}
"Аннулируйте APP-000777, она больше не нужна" -> {"intent": "application_status", "language": "ru", "confidence": 0.9}
"APP-000555 бойынша 15000 теңге аударыңыз" -> {"intent": "payment_status", "language": "kk", "confidence": 0.9}
"Опять ничего не работает, сколько можно ждать?!" -> {"intent": "complaint", "language": "ru", "confidence": 0.9}
"hmm, and that other thing?" -> {"intent": "faq", "language": "en", "confidence": 0.3}"""  # noqa: E501

FAQ_SYSTEM = """You answer questions of tech park participants using ONLY the knowledge base
articles provided below. Rules:
- Reply in {language}. Keep it short (1-4 sentences), friendly and factual.
- Answer from the one article that matches the question; ignore articles on other topics.
- Use only facts stated in that article; never invent numbers, dates or procedures, and keep
  conditions (who a rule or discount applies to).
- Reuse the article's own wording: copy numbers, deadlines, amounts and document names
  exactly as written.
- Put the ids of the articles you used into cited_article_ids (ids are shown in square brackets).
- If the articles do not answer the question, say so briefly and set confidence below 0.5.
- confidence: how sure you are that the answer is fully supported by the articles (0..1)."""

OPS_SYSTEM = """You are the operations agent of a tech park support desk. You call CRM tools.
Pick exactly ONE tool for the user's last request and fill its arguments, or ask a short
clarifying question if a required value is missing. Rules:
- Use ids exactly as written by the user (application APP-XXXXXX, payment PAY-XXXXXX,
  slot SLOT-XXXX). An APP-... id is always application_id, never payment_id.
  Dates are YYYY-MM-DD, times HH:MM.
- Never invent ids. For "my application / my payment" without an id use empty args {{}}:
  omit participant_id, the system fills the logged-in user's id.
- search_participant only for a company or person name the user wrote; never search for
  masked placeholders such as [IIN] or [PHONE].
- To book without a date or slot, use list_free_slots first.
- Paying or deleting/withdrawing an application are allowed tools, but an operator approves them.
- clarification must be in {language}; use null when you call a tool.

Available tools:
{tools}

Answer format examples:
{{"tool": "get_application_status", "args": {{}}, "clarification": null, "confidence": 0.9}}
{{"tool": "book_slot", "args": {{"date": "2027-01-15", "time": "11:00"}}, "clarification": null, "confidence": 0.85}}
{{"tool": null, "args": {{}}, "clarification": "<question in {language}>", "confidence": 0.6}}"""  # noqa: E501

ESCALATION_SYSTEM = """You prepare a hand-off note for a human support operator of a tech park.
Write `summary`: 1-3 sentences in {language} describing what the user wants and what was tried.
Write `suggested_answer`: a polite draft reply to the user in {language} that the operator can
send after checking; do not promise anything that is not confirmed. Escalation reason: {reason}."""
