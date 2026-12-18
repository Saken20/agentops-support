# AgentOps Support — dev shortcuts.
# Windows without make: run the same commands directly, e.g.
#   .venv\Scripts\python.exe -m pytest      |  docker compose up -d --build
#   .venv\Scripts\python.exe -m evals.run --llm fake

ifeq ($(OS),Windows_NT)
VENV_PY := .venv/Scripts/python.exe
else
VENV_PY := .venv/bin/python
endif
# venv python when it exists, else whatever `python` is on PATH (CI, containers)
PY ?= $(if $(wildcard $(VENV_PY)),$(VENV_PY),python)

COMPOSE ?= docker compose
EVAL_MODULE ?= evals.run
EVAL_ARGS ?=
SEED_ARGS ?=
DEMO_ARGS ?=
API_URL ?= http://localhost:8000

.DEFAULT_GOAL := help
.PHONY: help venv install up up-vllm up-ollama down down-volumes logs ps build \
        seed seed-local data data-check test test-fast lint format typecheck check \
        eval eval-fake eval-heldout demo demo-local demo-offline clean

help: ## list targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-14s %s\n", $$1, $$2}'

# ---------- local env ----------
venv: ## create .venv and install the package with dev extras
	python -m venv .venv
	$(VENV_PY) -m pip install --upgrade pip
	$(VENV_PY) -m pip install -e ".[dev]"

install: ## (re)install the package with dev extras into the current python
	$(PY) -m pip install -e ".[dev]"

.env: ## create .env from .env.example with random secrets (never overwrites)
	$(PY) scripts/init_env.py

# ---------- docker ----------
up: .env ## start api, crm-mcp, postgres(+seed), redis, jaeger, telegram bot; LLM = host Ollama
	$(COMPOSE) up -d --build
	@echo "API/widget: $(API_URL)/widget  panel: $(API_URL)/panel (OPERATOR_ACCOUNTS in .env)  Jaeger: http://127.0.0.1:16686"

up-vllm: .env ## same as up + vLLM (set DOCKER_LLM_BASE_URL=http://vllm:8000/v1 in .env)
	$(COMPOSE) --profile vllm up -d --build

up-ollama: .env ## same as up + containerised Ollama (DOCKER_LLM_BASE_URL=http://ollama:11434/v1)
	$(COMPOSE) --profile ollama up -d --build

down: ## stop every service (all profiles)
	$(COMPOSE) --profile vllm --profile ollama down

down-volumes: ## stop and delete volumes (CRM data, redis, training examples)
	$(COMPOSE) --profile vllm --profile ollama down -v

logs: ## follow logs
	$(COMPOSE) logs -f --tail=100

ps: ## service status / health
	$(COMPOSE) ps

build: ## build the app image
	$(COMPOSE) build

seed: ## load the mock CRM into the compose postgres if empty (SEED_ARGS=--reset to wipe first)
	$(COMPOSE) up -d --wait postgres
	$(COMPOSE) run --rm crm-seed python scripts/seed_crm.py $(SEED_ARGS)

seed-local: ## seed DATABASE_URL from .env (SQLite by default)
	$(PY) scripts/seed_crm.py $(SEED_ARGS)

# ---------- data ----------
data: ## regenerate synthetic KB / dialogs / injections / CRM seed (deterministic)
	$(PY) data/generate.py --seed 42

data-check: ## validate generated data without rewriting it
	$(PY) data/generate.py --check

# ---------- quality ----------
test: ## pytest with coverage (no docker, no live LLM)
	$(PY) -m pytest --cov-fail-under=60

test-fast: ## pytest without coverage, stop on first failure
	$(PY) -m pytest -x -q --no-cov

lint: ## ruff lint + format check
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

format: ## apply ruff fixes and formatting
	$(PY) -m ruff check --fix .
	$(PY) -m ruff format .

typecheck: ## mypy (strict for core/guardrails/llm, see pyproject)
	$(PY) -m mypy

check: lint typecheck test ## everything CI runs

# ---------- evals / demo ----------
eval: ## evals against the configured live LLM (LLM_BASE_URL/LLM_MODEL) -> evals/results.md
	$(PY) -m $(EVAL_MODULE) --llm live $(EVAL_ARGS)

eval-fake: ## evals with the deterministic offline LLM (smoke, seconds)
	$(PY) -m $(EVAL_MODULE) --llm fake $(EVAL_ARGS)

eval-heldout: ## live evals on data regenerated with seed 7 -> evals/results_heldout.md
	$(PY) data/generate.py --seed 7 --out evals/.cache/heldout
	$(PY) -m $(EVAL_MODULE) --llm live --no-injections --data-dir evals/.cache/heldout \
		--out evals/results_heldout.md $(EVAL_ARGS)

demo: ## the 3 DoD scenarios inside the running stack (make up first): postgres, crm-mcp, redis, jaeger
	$(COMPOSE) exec api python -m agentops.demo --use-env-infra $(DEMO_ARGS)

demo-local: ## the 3 scenarios in-process (temp SQLite, in-memory MCP) against the configured LLM
	$(PY) -m agentops.demo $(DEMO_ARGS)

demo-offline: ## the 3 scenarios with the deterministic offline LLM (no docker, no LLM)
	$(PY) -m agentops.demo --llm offline $(DEMO_ARGS)

clean: ## remove caches and local SQLite DB
	$(PY) -c "import shutil,pathlib; [shutil.rmtree(p, ignore_errors=True) for p in ('.pytest_cache','.mypy_cache','.ruff_cache','htmlcov')]; [pathlib.Path(f).unlink(missing_ok=True) for f in ('.coverage','coverage.xml','agentops.db')]"
