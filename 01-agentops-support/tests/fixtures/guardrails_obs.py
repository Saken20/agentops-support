"""Shared guardrails / observability fixtures (see docs/CONTRACT.md section 4.D)."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agentops.guardrails import DefaultActionPolicy, HeuristicInjectionDetector, RegexPIIMasker
from agentops.observability import setup_test_tracing


@pytest.fixture
def pii_masker() -> RegexPIIMasker:
    return RegexPIIMasker()


@pytest.fixture
def injection_detector() -> HeuristicInjectionDetector:
    return HeuristicInjectionDetector()


@pytest.fixture
def action_policy() -> DefaultActionPolicy:
    return DefaultActionPolicy()


@pytest.fixture
def span_exporter() -> Iterator[InMemorySpanExporter]:
    """Process-wide in-memory exporter (OTel allows one provider), emptied around each test."""
    exporter = setup_test_tracing()
    exporter.clear()
    yield exporter
    exporter.clear()
