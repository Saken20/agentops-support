"""OpenTelemetry provider setup: OTLP to Jaeger in prod, in-memory exporter in tests.

OTel allows ``set_tracer_provider`` once per process, so one SDK provider is installed
lazily and every later call only attaches span processors to it.
"""

from __future__ import annotations

import threading

from opentelemetry import trace
from opentelemetry.sdk.resources import SERVICE_NAME, Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
)
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agentops.core.config import Settings, get_settings
from agentops.core.logging import configure_logging, get_logger

log = get_logger(__name__)

_lock = threading.Lock()
_provider: TracerProvider | None = None
_test_exporter: InMemorySpanExporter | None = None
_attached: set[int] = set()  # id() of exporters already wired, keeps setup idempotent
_otlp_endpoints: set[str] = set()


def _ensure_provider(service_name: str) -> TracerProvider:
    """Install (once) and return the process-wide SDK provider."""
    global _provider
    if _provider is not None:
        return _provider
    current = trace.get_tracer_provider()
    if isinstance(current, TracerProvider):
        # someone (e.g. a test harness) already installed an SDK provider: reuse it
        _provider = current
        return current
    provider = TracerProvider(resource=Resource.create({SERVICE_NAME: service_name}))
    trace.set_tracer_provider(provider)
    _provider = provider
    return provider


def get_tracer_provider() -> TracerProvider | None:
    """The SDK provider installed by this module, if any."""
    return _provider


def setup_tracing(
    settings: Settings | None = None, *, exporter: SpanExporter | None = None
) -> TracerProvider | None:
    """Idempotent tracer setup.

    ``exporter`` given -> attached with a SimpleSpanProcessor (tests). Otherwise, when
    ``otel_enabled``, an OTLP gRPC exporter to ``otel_exporter_otlp_endpoint`` (Jaeger).
    Returns None when tracing is disabled.
    """
    s = settings or get_settings()
    if exporter is None and not s.otel_enabled:
        return None
    with _lock:
        provider = _ensure_provider(s.otel_service_name)
        if exporter is not None:
            if id(exporter) not in _attached:
                provider.add_span_processor(SimpleSpanProcessor(exporter))
                _attached.add(id(exporter))
            return provider
        endpoint = s.otel_exporter_otlp_endpoint
        if endpoint not in _otlp_endpoints:
            # imported lazily: grpc is heavy and unused in tests
            from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
                OTLPSpanExporter,
            )

            insecure = not endpoint.startswith("https://")
            provider.add_span_processor(
                BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint, insecure=insecure))
            )
            _otlp_endpoints.add(endpoint)
            log.info("tracing_enabled", endpoint=endpoint, service=s.otel_service_name)
        return provider


def setup_test_tracing() -> InMemorySpanExporter:
    """Install the global provider with one shared in-memory exporter; call ``clear()`` per test."""
    global _test_exporter
    with _lock:
        if _test_exporter is None:
            provider = _ensure_provider("agentops-test")
            exporter = InMemorySpanExporter()
            provider.add_span_processor(SimpleSpanProcessor(exporter))
            _attached.add(id(exporter))
            _test_exporter = exporter
        return _test_exporter


def setup_observability(settings: Settings | None = None) -> None:
    """JSON logging with the PII-masking processor + tracing (no-op when disabled)."""
    s = settings or get_settings()
    masker = None
    try:
        from agentops.guardrails.pii import RegexPIIMasker

        masker = RegexPIIMasker()
    except ImportError:  # pragma: no cover - guardrails is a sibling module built in parallel
        log.warning("pii_masker_unavailable")
    configure_logging(s.log_level, json=s.log_json, masker=masker)
    setup_tracing(s)
