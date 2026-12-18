# AgentOps Support

> Multi-agent customer support for a technopark: LangGraph agents, CRM tools behind an MCP
> server, human-in-the-loop operator panel, guardrails, observability and self-hosted inference.
> Kazakh, Russian and English throughout.

Мультиагентная система поддержки участников технопарка. Код, документация и evals лежат в
[`01-agentops-support/`](01-agentops-support/), подробное описание в
[README проекта](01-agentops-support/README.md).

## Коротко

- LangGraph-граф (guardrails -> router -> FAQ / ops -> эскалация). Инструменты CRM вызываются
  только через собственный MCP-сервер. Есть панель оператора с human-in-the-loop (HTMX),
  Telegram и веб-виджет.
- Маскирование ПДн (ИИН, телефоны, e-mail, карты), защита от prompt injection. Опасные действия
  выполняются только с HMAC-подписью оператора. Память в Redis, трейсинг OpenTelemetry -> Jaeger.
- Live-evals на self-hosted `qwen3:1.7b` (354 диалога kk/ru/en): task success 86.8%, tool-call
  accuracy 94.8%, intent 94.1%, эскалация P/R 0.88/0.94, 50/50 injection-атак заблокировано,
  p95 2.4 с на ход ([результаты](01-agentops-support/evals/results.md)).

## Быстрый старт

```bash
cd 01-agentops-support
make venv && make test     # офлайн: FakeLLM, SQLite, in-memory MCP, fakeredis
make .env && make up       # полный стек в Docker
```

Остальные варианты запуска (Ollama, vLLM, внешний API, Windows) описаны в разделе
[«Как запустить»](01-agentops-support/README.md#как-запустить).

CI: [`.github/workflows/agentops-support.yml`](.github/workflows/agentops-support.yml)
(ruff, mypy, pytest). Данные только синтетические.
