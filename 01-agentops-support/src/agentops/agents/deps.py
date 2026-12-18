"""Dependency bundle injected into the graph factory and ConversationService."""

from __future__ import annotations

from dataclasses import dataclass

from agentops.core.config import Settings
from agentops.core.protocols import (
    ActionPolicy,
    CRMToolClient,
    EscalationSink,
    InjectionDetector,
    LLMClient,
    MemoryStore,
    PIIMasker,
    Retriever,
    Summarizer,
)


@dataclass
class AgentDeps:
    settings: Settings
    llm: LLMClient
    retriever: Retriever
    crm: CRMToolClient
    memory: MemoryStore
    masker: PIIMasker
    injection_detector: InjectionDetector
    policy: ActionPolicy
    escalation_sink: EscalationSink
    summarizer: Summarizer | None = None
