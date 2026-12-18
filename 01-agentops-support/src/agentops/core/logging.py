"""JSON structured logging (structlog over stdlib) with a pluggable PII-masking hook.

Usage::

    configure_logging(level="INFO", json=True, masker=RegexPIIMasker())
    log = get_logger(__name__)
    log.info("tool_called", tool="get_application_status", args={...})

Every string in the event dict (nested dicts/lists included) passes through the
masker, so PII never reaches log sinks even if a caller forgets to mask.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import MutableMapping
from typing import Any, TextIO

import structlog
from opentelemetry import trace

from agentops.core.protocols import PIIMasker

_masker: PIIMasker | None = None


def set_pii_masker(masker: PIIMasker | None) -> None:
    """Install (or remove) the masker used by the logging processor at runtime."""
    global _masker
    _masker = masker


def get_pii_masker() -> PIIMasker | None:
    return _masker


def _mask_value(value: Any, masker: PIIMasker) -> Any:
    if isinstance(value, str):
        return masker.mask(value)
    if isinstance(value, dict):
        return {k: _mask_value(v, masker) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return type(value)(_mask_value(v, masker) for v in value)
    return value


def mask_pii_processor(
    _logger: Any, _method: str, event_dict: MutableMapping[str, Any]
) -> MutableMapping[str, Any]:
    masker = _masker
    if masker is None:
        return event_dict
    for key, value in list(event_dict.items()):
        event_dict[key] = _mask_value(value, masker)
    return event_dict


def add_trace_context(
    _logger: Any, _method: str, event_dict: MutableMapping[str, Any]
) -> MutableMapping[str, Any]:
    """Attach OTel trace/span ids so logs can be joined with Jaeger traces."""
    ctx = trace.get_current_span().get_span_context()
    if ctx.is_valid:
        event_dict.setdefault("trace_id", format(ctx.trace_id, "032x"))
        event_dict.setdefault("span_id", format(ctx.span_id, "016x"))
    return event_dict


def configure_logging(
    level: str | int = "INFO",
    *,
    json: bool = True,
    masker: PIIMasker | None = None,
    stream: TextIO | None = None,
) -> None:
    """Idempotent: safe to call from app factories and tests."""
    if masker is not None:
        set_pii_masker(masker)

    shared: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        add_trace_context,
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        mask_pii_processor,  # last: masks everything incl. rendered exceptions
    ]
    renderer: structlog.types.Processor = (
        structlog.processors.JSONRenderer(ensure_ascii=False)
        if json
        else structlog.dev.ConsoleRenderer(colors=False)
    )

    structlog.configure(
        processors=[*shared, structlog.stdlib.ProcessorFormatter.wrap_for_formatter],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=False,
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared,  # stdlib loggers (uvicorn, httpx) get the same treatment
        processors=[structlog.stdlib.ProcessorFormatter.remove_processors_meta, renderer],
    )
    handler = logging.StreamHandler(stream or sys.stdout)
    handler.setFormatter(formatter)
    handler.set_name("agentops")

    root = logging.getLogger()
    root.handlers = [h for h in root.handlers if h.get_name() != "agentops"]
    root.addHandler(handler)
    root.setLevel(level if isinstance(level, int) else level.upper())


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    logger: structlog.stdlib.BoundLogger = structlog.stdlib.get_logger(name)
    return logger
