"""LangGraph StateGraph factory: guard_in -> router -> worker -> guard_out -> escalation.

Dependencies are injected through AgentDeps (protocol implementations), so the same graph
runs against FakeLLM + in-memory fakes in tests and against Ollama + MCP in production.
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agentops.agents.deps import AgentDeps
from agentops.agents.nodes import AgentNodes
from agentops.core.telemetry import traced_node
from agentops.core.types import ConversationState, Route

GUARD_IN = "guard_in"
ROUTER = "router"
GUARD_OUT = "guard_out"
NODE_NAMES: tuple[str, ...] = (
    GUARD_IN,
    ROUTER,
    Route.FAQ_AGENT.value,
    Route.OPS_AGENT.value,
    Route.ESCALATION.value,
    Route.REFUSE.value,
    GUARD_OUT,
)


def _after_guard_in(state: ConversationState) -> str:
    return END if state.get("blocked") else ROUTER


def _after_router(state: ConversationState) -> str:
    return state.get("route", Route.FAQ_AGENT).value


def _after_guard_out(state: ConversationState) -> str:
    if state.get("needs_escalation") and not state.get("escalated"):
        return Route.ESCALATION.value
    return END


def build_graph(deps: AgentDeps) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Compile the support graph; every node is wrapped in an ``agent.node.<name>`` span."""
    nodes = AgentNodes(deps)
    graph: StateGraph[Any, Any, Any, Any] = StateGraph(ConversationState)
    impl: dict[str, Any] = {
        GUARD_IN: nodes.guard_in,
        ROUTER: nodes.router,
        Route.FAQ_AGENT.value: nodes.faq_agent,
        Route.OPS_AGENT.value: nodes.ops_agent,
        Route.ESCALATION.value: nodes.escalation,
        Route.REFUSE.value: nodes.refuse,
        GUARD_OUT: nodes.guard_out,
    }
    for name in NODE_NAMES:
        node: Any = traced_node(name)(impl[name])
        graph.add_node(name, node)

    graph.add_edge(START, GUARD_IN)
    graph.add_conditional_edges(GUARD_IN, _after_guard_in, [ROUTER, END])
    graph.add_conditional_edges(ROUTER, _after_router, [r.value for r in Route])
    for worker in (Route.FAQ_AGENT, Route.OPS_AGENT, Route.REFUSE):
        graph.add_edge(worker.value, GUARD_OUT)
    graph.add_conditional_edges(GUARD_OUT, _after_guard_out, [Route.ESCALATION.value, END])
    graph.add_edge(Route.ESCALATION.value, END)
    return graph.compile()
