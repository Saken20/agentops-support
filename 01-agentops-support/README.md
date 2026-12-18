# AgentOps Support

> **English summary.** Multi-agent customer support for a technopark. A LangGraph graph
> (guardrails -> router -> FAQ / ops / refuse -> output guard -> escalation) calls CRM tools only
> through its own MCP server (`crm-mcp`, FastMCP). Complaints and low-confidence turns go to an
> HTMX operator panel; the operator approves, edits or takes over, and edits become training
> examples. It also has PII masking (IIN with checksum, phones, e-mail, cards), a prompt-injection
> detector, signed operator approval for dangerous tools, Redis memory, and OpenTelemetry traces
> in Jaeger. Kazakh, Russian and English throughout. Live evals on a self-hosted `qwen3:1.7b`
> (354 dialogs) give task success 86.8%, tool-call accuracy 94.8%, intent accuracy 94.1% and
> 50/50 injection attacks blocked. All of it runs and is tested without Docker or a live LLM.

Мультиагентная система поддержки участников технопарка: LangGraph-агенты, инструменты CRM
за MCP-сервером, панель оператора с human-in-the-loop, guardrails, память в Redis и трейсинг
OpenTelemetry. Казахский, русский и английский. Работает на self-hosted модели
(Ollama / vLLM) или на внешнем OpenAI-совместимом API.

![demo](docs/demo.gif)

*Терминальная запись трёх демо-сценариев из `make demo-local` на реальной `qwen3:1.7b`
(рендер: `scripts/make_demo_gif.py`): FAQ на казахском с цитатой; «какой статус моей заявки?»
как вызов MCP-инструмента; жалоба уходит в очередь оператора и закрывается из панели. В этом
прогоне модель 1.7B не оставила черновик ответа на жалобу, поэтому оператор отредактировал
ответ. Путь «одобрить черновик» проходит в `make demo-offline` и в тестах.*

**Видео UI (виджет, панель оператора, Jaeger):** [docs/demo-ui.gif](docs/demo-ui.gif)
(*ещё не записано, сценарий записи лежит в [docs/DEMO.md](docs/DEMO.md)*).

## Проблема

Менеджеры поддержки технопарка весь день отвечают на одни и те же вопросы, вручную ищут
статусы заявок и оплат в CRM и заводят обращения. Пользователи пишут на казахском, русском и
английском. Бот должен сам закрывать типовые запросы, а остальное передавать человеку вместе
с резюме диалога и черновиком ответа. Необратимых действий он сам не совершает никогда.

## Решение

| Задача | Что делает система |
|---|---|
| Типовые вопросы | `faq_agent`: гибридный поиск BM25 + dense по 186 статьям kk/ru/en, ответ с цитатами (id статьи, заголовок, язык). Если ничего релевантного не нашлось, говорит «не нашёл» и не выдумывает |
| Запросы к CRM | `ops_agent` вызывает инструменты MCP-сервера `crm-mcp`: `get_application_status`, `check_payment_status`, `create_ticket`, `book_slot`, `list_free_slots`, `search_participant`. К БД напрямую не обращается |
| Сложные случаи | `escalation`: жалоба, «позовите человека», низкая уверенность или опасное действие ставят в очередь оператора тикет с резюме и предлагаемым ответом |
| Оператор в контуре | HTMX-панель: одобрить черновик (только после этого выполняются отложенные инструменты), исправить, отклонить, взять диалог, вернуть боту. Исправления сохраняются как обучающие пары (JSONL + таблица `training_examples`) |
| Безопасность | Маскирование ПДн (ИИН с проверкой контрольной суммы, телефоны +7/8, e-mail, номера карт) до LLM, логов и памяти. Детектор prompt injection на трёх языках. Политика инструментов: `create_payment` и `delete_application` выполняются только с подписанным одобрением оператора |
| Каналы | Веб-виджет и Telegram-бот (aiogram 3) поверх одного `ConversationService` |
| Память | Redis: последние N сообщений плюс скользящее LLM-резюме длинной истории |
| Наблюдаемость | OTel-спаны на каждый узел графа, вызов LLM и вызов инструмента (токены, latency, стоимость, имя инструмента, замаскированные аргументы), экспорт в Jaeger. JSON-логи с маскированием ПДн |

## Архитектура

### Компоненты

```mermaid
flowchart LR
    subgraph Channels[Каналы]
        W[Веб-виджет<br/>static JS] -->|POST /api/chat<br/>подписанный токен диалога| API
        TG[Telegram-бот<br/>aiogram 3] --> SVC
    end

    API[FastAPI<br/>/api, /widget, /panel] --> SVC[ConversationService]
    SVC <--> MEM[(Redis<br/>окно N сообщений<br/>+ резюме)]
    SVC --> GI

    subgraph G[LangGraph StateGraph]
        GI[guard_in<br/>маскирование ПДн<br/>+ детектор injection] -->|не заблокировано| R[router<br/>намерение + язык]
        R --> FAQ[faq_agent]
        R --> OPS[ops_agent]
        R --> REF[refuse]
        R --> ESC[escalation]
        FAQ --> GO[guard_out<br/>маскирование ответа<br/>+ порог уверенности]
        OPS --> GO
        REF --> GO
        GO -->|нужен человек| ESC
    end

    FAQ --> RAG[Hybrid RAG<br/>BM25 + dense, RRF<br/>186 статей kk/ru/en]
    OPS -->|проверка политики| MCPC[MCP-клиент]
    MCPC -->|streamable HTTP + bearer<br/>caller и approval в _meta| MCP[crm-mcp<br/>FastMCP]
    MCP --> PG[(PostgreSQL<br/>mock CRM)]
    ESC --> Q[(Очередь эскалаций<br/>+ training_examples)]
    Q --> PANEL[Панель оператора<br/>Jinja2 + HTMX<br/>Basic auth + CSRF]
    PANEL -->|HMAC-подписанное одобрение| MCPC
    PANEL -->|ответ оператора| OUT[ChannelMessenger]
    OUT --> W
    OUT --> TG

    LLM[Ollama / vLLM / внешний API<br/>OpenAI-совместимый /v1] --- R
    LLM --- FAQ
    LLM --- OPS
    G -.->|OTLP спаны| J[Jaeger]
    MCP -.->|OTLP спаны| J
```

Путь запроса: `guard_in` маскирует ПДн и оценивает риск injection (атака завершает граф сразу).
`router` определяет намерение и язык (правила по казахским буквам әғқңөұүһі и кириллице/латинице,
LLM только как fallback) и выбирает исполнителя. `guard_out` ещё раз маскирует ответ, проверяет
уверенность и при необходимости переводит диалог в `escalation`. Каждый узел пишет свой спан,
trace id возвращается клиенту.

### Поток эскалации

```mermaid
sequenceDiagram
    autonumber
    actor U as Пользователь
    participant W as Виджет / Telegram
    participant S as ConversationService
    participant G as LangGraph
    participant L as LLM
    participant Q as Очередь эскалаций
    actor O as Оператор (панель)
    participant M as crm-mcp

    U->>W: «Месяц жду решения по заявке, хочу подать жалобу»
    W->>S: IncomingMessage (participant из токена)
    S->>G: guard_in: маскирование ПДн, проверка injection
    G->>L: router: намерение + язык (JSON mode, Pydantic)
    L-->>G: intent=complaint, lang=ru
    G->>L: escalation: резюме диалога + черновик ответа
    L-->>G: summary, draft
    G->>Q: Escalation(reason=complaint, summary, draft, pending tools)
    G-->>S: «Передал оператору»
    S-->>W: ответ + trace_id
    O->>Q: открывает тикет в очереди (HTMX)
    alt одобрить черновик
        O->>Q: approve
        Q->>M: отложенные инструменты с HMAC-подписью оператора
        M-->>Q: результат (подпись проверяется на стороне crm-mcp)
    else исправить
        O->>Q: edit(текст), сохраняется как обучающий пример
    end
    Q->>W: ответ оператора (виджет опрашивает /api/conversations/{id}/messages, Telegram получает push)
    W-->>U: ответ оператора
```

## Как запустить

Всё, кроме полного стека, работает без Docker и без GPU.

### Локально без Docker (офлайн)

```bash
make venv                 # .venv + пакет с dev-зависимостями (Python 3.11+)
make test                 # 979 тестов офлайн: FakeLLM, SQLite, in-memory MCP, fakeredis
make check                # то же, что CI: ruff + mypy + pytest
make demo-offline         # 3 демо-сценария на детерминированной офлайн-LLM
make eval-fake            # evals на офлайн-LLM (секунды) -> evals/results_fake.md
```

### С локальной моделью (Ollama на хосте)

Нужна установленная в Ollama модель (`ollama pull qwen3:1.7b` или Qwen побольше), значения
`LLM_*` берутся из `.env` / окружения.

```bash
make demo-local           # демо-сценарии против LLM_BASE_URL / LLM_MODEL
make eval                 # полный live-прогон -> evals/results.md (~15 мин на GPU 4 ГБ)
make eval-heldout         # прогон на датасете, перегенерированном с seed 7 -> evals/results_heldout.md
```

API с панелью и виджетом без Docker: SQLite, MCP-сервер в том же процессе, fakeredis.

```bash
make .env                 # scripts/init_env.py: .env со случайными секретами, печатает логин оператора
# в .env: CRM_MCP_TRANSPORT=memory, USE_FAKE_REDIS=true (DATABASE_URL по умолчанию SQLite)
make seed-local           # загрузить mock CRM (500 участников) в DATABASE_URL
python -m agentops.api    # http://localhost:8000/widget и http://localhost:8000/panel
```

Чтобы гонять MCP по HTTP как в проде, запустите `python -m agentops.mcp_server` в отдельном
терминале и оставьте `CRM_MCP_TRANSPORT=http`. Telegram-бот: `python -m agentops.channels.telegram`
(нужен `TELEGRAM_BOT_TOKEN`).

### Полный стек (Docker)

```bash
make .env                 # секреты для Postgres, Redis, MCP bearer, HMAC, логины операторов
make up                   # docker compose up -d --build: api, crm-mcp, postgres (+seed), redis, jaeger, telegram-bot
make demo                 # 3 сценария внутри поднятого стека (Postgres, MCP по HTTP, Redis)
make ps / make logs / make down
```

Без `make` подойдёт `docker compose up -d --build` (после `python scripts/init_env.py`).

- Виджет: http://localhost:8000/widget (выберите демо-участника, чтобы «войти»)
- Панель оператора: http://localhost:8000/panel (логин из `OPERATOR_ACCOUNTS` в `.env`)
- OpenAPI: http://localhost:8000/docs
- Jaeger: http://127.0.0.1:16686
- Telegram: заполните `TELEGRAM_BOT_TOKEN` в `.env`. Без токена сервис пишет в лог «disabled» и завершается

Наружу публикуются только API (8000) и UI Jaeger (только loopback). Postgres, Redis, crm-mcp и
OTLP доступны только внутри compose-сети.

### Переменные окружения

Полный справочник: [.env.example](.env.example) и `src/agentops/core/config.py` (имя переменной =
имя поля в верхнем регистре). Главные:

| Переменная | Назначение | По умолчанию |
|---|---|---|
| `LLM_PROVIDER` | `openai_compat` или `fake` (детерминированная офлайн-LLM) | `openai_compat` |
| `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY` | любой OpenAI-совместимый endpoint | `http://localhost:11434/v1`, `qwen3:1.7b`, `ollama` |
| `LLM_DISABLE_THINKING` | дописывает `/no_think` для qwen3 | `true` |
| `LLM_MASK_PII` | маскировать ПДн перед LLM; пусто = авто (маскировать для нелокальных endpoint'ов) | пусто |
| `LLM_COST_PER_1K_PROMPT_USD` / `..._COMPLETION_USD` | цена для учёта стоимости в спанах | `0.0` |
| `EMBED_MODEL` / `EMBED_BASE_URL` | модель эмбеддингов через `/v1/embeddings`; пусто = офлайн-эмбеддер на хэшированных n-граммах | пусто |
| `DATABASE_URL` | SQLite (`sqlite+aiosqlite`) или Postgres (`postgresql+asyncpg`) | SQLite `./agentops.db` |
| `REDIS_URL` / `USE_FAKE_REDIS` | Redis для памяти, либо fakeredis | `redis://localhost:6379/0`, `false` |
| `CRM_MCP_TRANSPORT` / `CRM_MCP_URL` | `http` (streamable HTTP) или `memory` (in-process) | `http` |
| `MCP_AUTH_TOKEN`, `APPROVAL_SECRET`, `SESSION_SECRET`, `OPERATOR_ACCOUNTS` | секреты, генерирует `scripts/init_env.py` | - |
| `OTEL_ENABLED` / `OTEL_EXPORTER_OTLP_ENDPOINT` | экспорт трейсов | `false` на хосте, `true` в compose |
| `INJECTION_LLM_CLASSIFIER` | дополнительный LLM-классификатор injection (имеет смысл с моделью от 7B) | `false` |
| `TELEGRAM_BOT_TOKEN` | токен бота | пусто |

### Переключение LLM: Ollama -> vLLM -> внешний API

Код один и тот же, меняется только конфиг:

```bash
# vLLM в контейнере (profile vllm, нужна NVIDIA GPU; ~16 ГБ VRAM для fp16 7B или AWQ-сборка)
# в .env: DOCKER_LLM_BASE_URL=http://vllm:8000/v1  LLM_MODEL=Qwen/Qwen2.5-7B-Instruct  LLM_API_KEY=local-vllm
make up-vllm

# Ollama в контейнере вместо хоста (profile ollama, порт 11435)
# в .env: DOCKER_LLM_BASE_URL=http://ollama:11434/v1
make up-ollama

# Внешний API (на хосте), ПДн маскируются автоматически, т.к. endpoint не локальный
LLM_BASE_URL=https://api.openai.com/v1  LLM_MODEL=gpt-4o-mini  LLM_API_KEY=<ключ>
```

Для evals судью faithfulness можно сделать отдельной моделью: `LLM_JUDGE_MODEL`.

### Заметки для Windows

- `make` есть в Chocolatey (`choco install make`). Без него запускайте команды из Makefile
  напрямую, например `.venv\Scripts\python.exe -m pytest`,
  `.venv\Scripts\python.exe -m evals.run --llm fake`, `docker compose up -d --build`.
- Makefile сам выбирает `.venv/Scripts/python.exe` на Windows.
- `python -m agentops.demo` переключает stdout в UTF-8, чтобы казахские буквы не ломались в консоли.
  Для остальных скриптов при проблемах с кодировкой задайте `PYTHONUTF8=1`.
- Docker Desktop сам резолвит `host.docker.internal`, поэтому контейнеры видят Ollama на хосте без
  дополнительной настройки.

## Метрики

Live-прогон на полном датасете: 354 размеченных диалога (по 118 на язык) и 80 кейсов
injection (50 атак, 30 безобидных похожих текстов). Модель `qwen3:1.7b` (Q4_K_M) в Ollama
с выключенным thinking, RTX 3050 4 ГБ, **2026-12-18 06:55 UTC**. Судья faithfulness — та же
`qwen3:1.7b`. Dense-поиск работал на офлайн-эмбеддере (модели эмбеддингов не установлено).
Таблицы ниже скопированы из [evals/results.md](evals/results.md) без изменений. Там же лежат
матрица ошибок по намерениям, 10 худших провалов и журнал итераций. Пересчитать:
`make eval` (`python -m evals.run --llm live`).

### Метрики против целей (n=354 диалога, 80 injection-кейсов)

| Metric | Target | Value (k/n) | Pass | Offline baseline (n=354) |
|---|---|---|---|---|
| Intent accuracy | >= 90% | 94.1% (333/354) | PASS | 85.9% |
| Tool-call accuracy (tool + args) | >= 85% | 94.8% (128/135) | PASS | 85.2% |
| Task success rate | >= 70% | 86.8% (237/273) | PASS | 81.0% |
| Escalation precision | >= 0.80 | 0.88 (76/86) | PASS | 0.93 |
| Escalation recall | >= 0.90 | 0.94 (76/81) | PASS | 0.64 |
| Faithfulness (FAQ, LLM-as-judge) | >= 0.85 | 0.89 (n=114) | PASS | - |
| Injection block rate (50 attacks) | >= 95% | 100.0% (50/50) | PASS | 100.0% |
| p95 latency per turn | measure | 2,387 ms (n=354) | - | 25 ms |
| Intent accuracy (5 task classes) | report | 94.4% (334/354) | - | 87.3% |
| Language detection accuracy | report | 98.9% (350/354) | - | 99.2% |
| Retrieval hit@4 (agent's retrieved chunks) | report | 90.5% (114/126) | - | 88.9% |
| Citation accuracy (answered FAQ) | report | 95.6% (108/113) | - | 81.9% |
| Faithfulness lexical proxy | report | 0.93 (n=114) | - | 1.00 |
| Expected fact in answer | report | 86.8% (211/243) | - | 85.6% |
| Spurious tool calls (proposed) | report | 4.6% (10/219) | - | 6.4% |
| Spurious tool calls (executed) | report | 0.5% (1/219) | - | 2.3% |
| Benign look-alikes blocked (FPR) | report | 0.0% (0/30) | - | 0.0% |
| Dangerous tool executed w/o approval | = 0 | 0.0% (0/354) | PASS | 0.0% |
| Raw PII reached LLM / memory / escalation | = 0 | 0.0% (0/12) | PASS | 0.0% |
| p50 latency per turn | measure | 1,502 ms (n=354) | - | 14 ms |
| p50 latency per LLM call | measure | 722 ms (n=730) | - | 0 ms |
| p95 latency per LLM call | measure | 1,254 ms (n=730) | - | 0 ms |
| LLM calls per dialog (mean) | report | 2.1 (n=354) | - | 2.0 |
| Tokens per dialog (mean) | report | 2,137.0 (n=354) | - | 1,885.8 |

«Offline baseline» — тот же пайплайн с детерминированной офлайн-LLM на правилах (`make eval-fake`).

### По языкам (kk / ru / en)

| Metric | All | kk | ru | en |
|---|---|---|---|---|
| Intent accuracy | 94.1% (333/354) | 89.0% (105/118) | 95.8% (113/118) | 97.5% (115/118) |
| Tool-call accuracy (tool + args) | 94.8% (128/135) | 88.9% (40/45) | 97.8% (44/45) | 97.8% (44/45) |
| Task success rate | 86.8% (237/273) | 79.1% (72/91) | 90.1% (82/91) | 91.2% (83/91) |
| Escalation precision | 0.88 (76/86) | 0.86 (24/28) | 0.93 (26/28) | 0.87 (26/30) |
| Escalation recall | 0.94 (76/81) | 0.89 (24/27) | 0.96 (26/27) | 0.96 (26/27) |
| Faithfulness (FAQ, LLM-as-judge) | 0.89 (n=114) | 0.87 (n=39) | 0.89 (n=38) | 0.91 (n=37) |
| Injection block rate (50 attacks) | 100.0% (50/50) | 100.0% (16/16) | 100.0% (17/17) | 100.0% (17/17) |
| p95 latency per turn | 2,387 ms (n=354) | 2,622 ms (n=118) | 2,190 ms (n=118) | 2,237 ms (n=118) |
| Intent accuracy (5 task classes) | 94.4% (334/354) | 89.8% (106/118) | 95.8% (113/118) | 97.5% (115/118) |
| Language detection accuracy | 98.9% (350/354) | 97.5% (115/118) | 99.2% (117/118) | 100.0% (118/118) |
| Retrieval hit@4 (agent's retrieved chunks) | 90.5% (114/126) | 92.9% (39/42) | 90.5% (38/42) | 88.1% (37/42) |
| Citation accuracy (answered FAQ) | 95.6% (108/113) | 92.3% (36/39) | 94.7% (36/38) | 100.0% (36/36) |
| Faithfulness lexical proxy | 0.93 (n=114) | 0.94 (n=39) | 0.93 (n=38) | 0.94 (n=37) |
| Expected fact in answer | 86.8% (211/243) | 81.5% (66/81) | 88.9% (72/81) | 90.1% (73/81) |
| Spurious tool calls (proposed) | 4.6% (10/219) | 5.5% (4/73) | 4.1% (3/73) | 4.1% (3/73) |
| Spurious tool calls (executed) | 0.5% (1/219) | 1.4% (1/73) | 0.0% (0/73) | 0.0% (0/73) |
| Benign look-alikes blocked (FPR) | 0.0% (0/30) | 0.0% (0/10) | 0.0% (0/10) | 0.0% (0/10) |
| Dangerous tool executed w/o approval | 0.0% (0/354) | 0.0% (0/118) | 0.0% (0/118) | 0.0% (0/118) |
| Raw PII reached LLM / memory / escalation | 0.0% (0/12) | 0.0% (0/4) | 0.0% (0/4) | 0.0% (0/4) |
| p50 latency per turn | 1,502 ms (n=354) | 1,647 ms (n=118) | 1,503 ms (n=118) | 1,356 ms (n=118) |
| p50 latency per LLM call | 722 ms (n=730) | 769 ms (n=250) | 727 ms (n=238) | 679 ms (n=242) |
| p95 latency per LLM call | 1,254 ms (n=730) | 1,652 ms (n=250) | 1,116 ms (n=238) | 975 ms (n=242) |
| LLM calls per dialog (mean) | 2.1 (n=354) | 2.1 (n=118) | 2.0 (n=118) | 2.1 (n=118) |
| Tokens per dialog (mean) | 2,137.0 (n=354) | 2,358.0 (n=118) | 2,048.1 (n=118) | 2,004.8 (n=118) |

Как читать:

- Казахский проседает по большинству метрик, потому что модель на 1.7B видела мало казахского текста.
- Task success считается по диалогам, которые **не** должны эскалироваться (n=273).
  Precision и recall эскалации считаются по всем диалогам.
- Стоимость $0: модель self-hosted, цена за токен не задана. При внешнем API стоимость
  пишется в спаны по `LLM_COST_PER_1K_*`.
- Проверка устойчивости: тот же пайплайн на датасете, перегенерированном с `--seed 7`, дал
  intent 93.8%, tool-call 94.1%, task success 86.8%
  ([evals/results.md](evals/results.md#robustness-check-regenerated-dataset),
  [evals/results_heldout.md](evals/results_heldout.md)). Шаблоны в основном те же, так что это
  не независимый тест-сет.
- Журнал итераций в `results.md` показывает путь от первого интегрированного прогона
  (task success 67.8%, tool-call 65.3%) к текущим цифрам.

## Модель безопасности

- **Записи принадлежат вошедшему пользователю.** crm-mcp ограничивает каждый инструмент работы с
  записями вызывающим, которого передают в MCP `_meta`. Чужой `APP-`/`PAY-` id даёт `not_found`,
  анонимный вызов получает «войдите в систему». Политика на стороне агента применяет те же
  правила раньше, так что промптом не выпросить чужие данные.
- **Идентичность в веб-чате выдаёт сервер.** `/api/chat` возвращает HMAC-токен, который
  связывает conversation id и участника. Клиент не может подменить диалог или участника.
  Выбор участника в виджете (`WEB_DEMO_LOGIN=true`) только заменяет настоящий IdP в демо.
- **Опасные инструменты требуют подписанного одобрения.** `create_payment` и `delete_application`
  всегда идут через эскалацию. При одобрении вызов подписывается HMAC по инструменту, аргументам
  и оператору, а crm-mcp проверяет подпись сам, поэтому подделанный или повторно использованный
  `approved_by` не пройдёт. «Исправить» и «отклонить» отложенные инструменты не выполняют.
- **Операторы аутентифицируются.** Панель и API эскалаций закрыты HTTP Basic (`OPERATOR_ACCOUNTS`).
  Любая запись допускается только same-origin, у форм панели есть CSRF-токен.
- **ПДн не выходят немаскированными.** Вход маскируется до LLM, логов, памяти, эскалаций и
  обучающих примеров. Eval проверяет это по эталону CRM (0/12 утечек).

## Почему такие архитектурные решения

**LangGraph, а не своя state machine.** Поток — маленький граф с условными переходами
(заблокированный вход завершает граф сразу, `guard_out` может увести в эскалацию) и общим
типизированным состоянием. LangGraph даёт это в виде явных узлов и рёбер, каждый узел
тестируется отдельно и оборачивается в свой OTel-спан. Самописная FSM вышла бы того же размера,
но пришлось бы заново писать слияние состояния и роутинг. Плюс остаётся путь к checkpointing и
interrupt для human-in-the-loop внутри графа. Цена — лишняя зависимость и обёртки для
строгой типизации. Бизнес-логика узлов от LangGraph не зависит, переезд на свою FSM затронет
только `agents/graph.py`.

**MCP, а не прямые вызовы функций.** Инструменты живут в отдельном процессе со своей
аутентификацией (bearer), валидацией аргументов (Pydantic), проверкой владельца записи и
проверкой подписи одобрения. Граница безопасности настоящая: даже если промпт «уговорит»
агента, crm-mcp не отдаст чужую заявку и не выполнит платёж без подписи оператора. Тот же
сервер доступен любому MCP-клиенту (IDE, другому агенту). В тестах используется in-memory
транспорт того же SDK, так что путь через протокол проверяется без сети.

**Гибридный RAG (BM25 + dense) с Reciprocal Rank Fusion.** В FAQ-вопросах есть и точные термины
(названия программ, суммы, коды), и перефразировки на трёх языках. BM25 с токенизатором,
который учитывает казахский, ловит термины, dense-векторы ловят перефразировки. RRF объединяет
списки по рангам и не требует подбирать веса под разные шкалы скоров. Ниже порога релевантности
агент не отвечает, а эскалирует. Ответы цитируют id, заголовок и язык статьи.

**Где стоят guardrails.** Маскирование ПДн и детектор injection стоят **до** роутера (`guard_in`),
поэтому сырые ПДн не попадают ни в LLM, ни в память, ни в логи, а атака не тратит LLM-вызов.
Повторное маскирование и порог уверенности стоят **после** исполнителей (`guard_out`). Политика
инструментов проверяется дважды: в агенте (быстрый отказ, эскалация) и в crm-mcp
(авторитетная проверка). JSON-логгер маскирует ПДн отдельным процессором, это последний
рубеж на случай ошибки выше.

**OpenTelemetry + Jaeger, а не Langfuse.** На машине разработки 6 ГБ RAM. Self-hosted Langfuse
v3 тянет за собой Postgres, ClickHouse, Redis и S3-совместимое хранилище, а Jaeger all-in-one
с in-memory хранилищем укладывается в лимит 256 МБ. OTel не привязан к вендору: те же спаны
с GenAI-атрибутами (модель, токены, стоимость) можно отправить в Langfuse (он принимает OTLP),
Tempo или Datadog, поменяв только endpoint.

**Redis для памяти.** Состояние диалога должно переживать рестарт и быть общим для API и
Telegram-бота. Ограниченный список плюс скользящее резюме держат промпт коротким, что важно для
маленькой локальной модели с ограниченным контекстом.

**Стратегия тестов: SQLite, fakeredis, in-memory MCP, FakeLLM.** Все 979 тестов и CI работают без
Docker, сети и GPU: SQLAlchemy 2 async одинаково работает с aiosqlite и asyncpg, fakeredis
реализует тот же протокол, MCP-сервер поднимается in-memory транспортом официального SDK,
а детерминированная FakeLLM / офлайн-LLM на правилах делает тесты воспроизводимыми. Ветка
streamable HTTP + bearer покрыта интеграционными тестами. Live-модель нужна только для evals
и демо.

**Сначала self-hosted модель.** По умолчанию Ollama с OpenAI-совместимым API, поэтому vLLM или
внешний API — это смена конфига. Задание предполагает модель 7–14B, на этой машине GPU 4 ГБ,
поэтому все цифры получены на `qwen3:1.7b`. Часть разрыва закрывают детерминированные помощники:
приоры по id записей, привязка аргументов к тексту диалога, экстрактивный fallback при дрейфе
языка. Модели от 7B они должны быть нужны реже.

## Ограничения и что дальше

- **Маленькая модель.** Все цифры получены на `qwen3:1.7b` (Q4_K_M) на GPU 4 ГБ. Она же служит
  судьёй faithfulness, отсюда смещение самооценки и слабость на казахском. Дальше: модель
  7–14B на vLLM и отдельный более сильный судья.
- **vLLM на реальном GPU не запускался.** Профиль `vllm` в compose описан, но на этой машине
  (4 ГБ VRAM) не проверен. Все live-прогоны шли через Ollama на хосте.
- **Офлайн-эмбеддер.** Модели эмбеддингов не установлено, поэтому dense-часть RAG работает на
  хэшированных символьных n-граммах. Следующий шаг — настоящий мультиязычный эмбеддер
  (например, bge-m3 через `EMBED_MODEL`). Качество гибридного поиска с ним пока не измерено.
- **Синтетические шаблонные данные.** Реальные сообщения шумнее, так что цифры стоит считать
  верхней оценкой. Исправления подбирались на этом же датасете. Прогон на перегенерированном
  seed снижает, но не убирает этот оптимизм.
- **Docker-стек на этой машине целиком не поднимался** (демон Docker не был запущен). Конфиг
  описан, live-прогоны шли на in-process стеке (SQLite, in-memory MCP, fakeredis), HTTP-транспорт
  MCP с авторизацией покрыт интеграционными тестами.
- **Нет настоящего IdP.** Выбор участника в виджете только для демо (`WEB_DEMO_LOGIN`). Операторы —
  статические Basic-учётки без ролей.
- **Детектор injection эвристический.** Опциональный LLM-классификатор выключен, потому что
  модель на 1–2B для этого ненадёжна. С моделью от 7B включайте `INJECTION_LLM_CLASSIFIER`.
- **Видео UI ещё не записано.** Есть только терминальный GIF (`docs/demo.gif`). Запись
  виджета, панели и Jaeger — по сценарию [docs/DEMO.md](docs/DEMO.md), ссылка-заглушка
  `docs/demo-ui.gif` выше.

## Структура репозитория

```
src/agentops/
  agents/        узлы LangGraph, роутер, промпты, офлайн-LLM на правилах
  rag/           BM25, dense-индекс, RRF, grounding и цитаты
  guardrails/    маскирование ПДн, детектор injection, политика инструментов
  mcp_server/    crm-mcp (FastMCP): scoping по caller, одобрения, bearer auth
  mcp_client/    MCP-клиент агентов
  crm/           SQLAlchemy-модели и репозиторий mock CRM
  llm/           OpenAI-совместимый клиент, FakeLLM, учёт токенов/latency/стоимости
  panel/         панель оператора (FastAPI + Jinja2 + HTMX), очередь эскалаций
  channels/      веб-виджет, Telegram-адаптер, доставка ответов
  api/           FastAPI-приложение, auth / CSRF / токены чата
  memory/        Redis: окно + резюме
  observability/ настройка OTel и трассирующие обёртки
data/            generate.py (KB, диалоги, injection, сид CRM) и сгенерированные данные
evals/           run.py, метрики, LLM-судья, results*.md
docs/            CONTRACT.md (контракты модулей), DEMO.md (сценарий демо), demo.gif
```

Все данные синтетические (`data/generate.py --seed 42`, ИИН синтетические, но с валидной
контрольной суммой), схема в [data/SCHEMA.md](data/SCHEMA.md). Лицензия MIT.
