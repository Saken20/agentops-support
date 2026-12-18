# syntax=docker/dockerfile:1.7
# One image for api, crm-mcp, crm-seed and telegram-bot; the compose `command` picks the role.
ARG PYTHON_VERSION=3.11

# ---------- builder: resolve dependencies into an isolated venv ----------
FROM python:${PYTHON_VERSION}-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH

WORKDIR /build
RUN python -m venv /opt/venv

# Deps only (not the package): this layer is cached until pyproject.toml changes.
COPY pyproject.toml ./
RUN python -c "import tomllib; print('\n'.join(tomllib.load(open('pyproject.toml','rb'))['project']['dependencies']))" \
        > requirements.txt \
    && pip install -r requirements.txt

# ---------- runtime ----------
FROM python:${PYTHON_VERSION}-slim AS runtime

LABEL org.opencontainers.image.title="agentops-support" \
      org.opencontainers.image.description="Multi-agent support (LangGraph + MCP + HITL), kk/ru/en"

# Code runs from /app/src (not site-packages) so config.PROJECT_ROOT resolves to /app and finds data/.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/app/src:/app \
    APP_ENV=prod \
    TRAINING_EXAMPLES_PATH=/app/var/training_examples.jsonl

RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --home-dir /app --shell /usr/sbin/nologin app

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY pyproject.toml README.md ./
COPY src ./src
COPY data ./data
COPY evals ./evals
COPY scripts ./scripts

# Writable dir for operator edits (training examples); a named volume mounted here inherits the owner.
RUN mkdir -p /app/var && chown -R app:app /app/var

USER app
EXPOSE 8000 8001

HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=5 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen(os.environ.get('HEALTHCHECK_URL','http://127.0.0.1:8000/health'), timeout=4)"

CMD ["python", "-m", "agentops.api"]
