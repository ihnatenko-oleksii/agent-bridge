"""Graph construction and compilation for AgentBridge v1 and v2."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from agentbridge.config import DEFAULT_GRAPH_VERSION
from agentbridge.graph.nodes import (
    create_nodes,
    fan_out_research_workers,
    route_after_claim_verifier,
    route_after_framework_research,
    route_after_input_check,
)
from agentbridge.llm import ModelRouter, build_model_router, wrap_single_llm
from agentbridge.schemas import AgentBridgeState
from agentbridge.tools.fetcher import PageCache
from agentbridge.tools.search import SearchClient, build_search_tool


def build_graph(
    *,
    llm=None,
    model_router: ModelRouter | None = None,
    search_tool=None,
    search_client: SearchClient | None = None,
    page_fetcher: Callable[[str], str | None] | None = None,
    page_cache: PageCache | None = None,
    checkpointer=None,
    version: Literal["v1", "v2"] = DEFAULT_GRAPH_VERSION,
):
    if model_router is not None:
        router = model_router
    elif llm is not None:
        router = wrap_single_llm(llm)
    else:
        router = build_model_router()

    search_tool = search_tool or build_search_tool(search_client=search_client)
    checkpointer = checkpointer or MemorySaver()

    nodes = create_nodes(
        router,
        search_tool,
        search_client=search_client,
        page_fetcher=page_fetcher,
        page_cache=page_cache,
    )

    graph_builder = StateGraph(AgentBridgeState)

    if version == "v1":
        graph_builder.add_node("input_check", nodes.input_check)
        graph_builder.add_node("client_context_extractor", nodes.client_context_extractor)
        graph_builder.add_node("framework_research", nodes.framework_research)
        graph_builder.add_node("research_tools", ToolNode([search_tool]))
        graph_builder.add_node("framework_analyst", nodes.framework_analyst)
        graph_builder.add_node("comparison", nodes.comparison)
        graph_builder.add_node("recommendation_writer", nodes.recommendation_writer)

        graph_builder.add_edge(START, "input_check")
        graph_builder.add_conditional_edges(
            "input_check",
            route_after_input_check,
            {
                "ready": "client_context_extractor",
                "needs_more_context": END,
            },
        )
        graph_builder.add_edge("client_context_extractor", "framework_research")
        graph_builder.add_conditional_edges(
            "framework_research",
            route_after_framework_research,
            {
                "research_tools": "research_tools",
                "framework_analyst": "framework_analyst",
            },
        )
        graph_builder.add_edge("research_tools", "framework_research")
        graph_builder.add_edge("framework_analyst", "comparison")
        graph_builder.add_edge("comparison", "recommendation_writer")
        graph_builder.add_edge("recommendation_writer", END)
        return graph_builder.compile(checkpointer=checkpointer)

    if version != "v2":
        raise ValueError(f"Unsupported graph version: {version!r}. Expected 'v1' or 'v2'.")

    graph_builder.add_node("doc_ingest", nodes.doc_ingest)
    graph_builder.add_node("input_check", nodes.input_check)
    graph_builder.add_node("client_context_extractor", nodes.client_context_extractor)
    graph_builder.add_node("research_planner", nodes.research_planner)
    graph_builder.add_node("research_worker", nodes.research_worker)
    graph_builder.add_node("evidence_reducer", nodes.evidence_reducer)
    graph_builder.add_node("framework_analyst", nodes.framework_analyst)
    graph_builder.add_node("comparison", nodes.comparison)
    graph_builder.add_node("recommendation_writer", nodes.recommendation_writer)
    graph_builder.add_node("claim_verifier", nodes.claim_verifier)

    graph_builder.add_edge(START, "doc_ingest")
    graph_builder.add_edge("doc_ingest", "input_check")
    graph_builder.add_conditional_edges(
        "input_check",
        route_after_input_check,
        {
            "ready": "client_context_extractor",
            "needs_more_context": END,
        },
    )
    graph_builder.add_edge("client_context_extractor", "research_planner")
    graph_builder.add_conditional_edges(
        "research_planner",
        fan_out_research_workers,
        ["research_worker"],
    )
    graph_builder.add_edge("research_worker", "evidence_reducer")
    graph_builder.add_edge("evidence_reducer", "framework_analyst")
    graph_builder.add_edge("framework_analyst", "comparison")
    graph_builder.add_edge("comparison", "recommendation_writer")
    graph_builder.add_edge("recommendation_writer", "claim_verifier")
    graph_builder.add_conditional_edges(
        "claim_verifier",
        route_after_claim_verifier,
        {
            "revise": "recommendation_writer",
            "done": END,
        },
    )

    return graph_builder.compile(checkpointer=checkpointer)
