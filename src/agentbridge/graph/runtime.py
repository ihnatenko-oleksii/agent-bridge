"""Runtime helpers for CLI, UI, and notebooks."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Literal

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from agentbridge.config import (
    DEFAULT_GRAPH_VERSION,
    DEFAULT_PROFILE,
    get_settings,
    load_project_dotenv,
    validate_runtime_settings,
)
from agentbridge.graph.builder import build_graph
from agentbridge.graph.helpers import format_graph_result, get_interrupt_payload, make_graph_config
from agentbridge.llm import build_model_router
from agentbridge.schemas import AgentBridgeState


@lru_cache(maxsize=8)
def get_runtime_graph(
    profile: str = DEFAULT_PROFILE,
    version: Literal["v1", "v2"] = DEFAULT_GRAPH_VERSION,
):
    return build_graph(model_router=build_model_router(profile), version=version)


def prepare_runtime(
    *,
    require_langsmith: bool = False,
    profile: str = DEFAULT_PROFILE,
    version: Literal["v1", "v2"] = DEFAULT_GRAPH_VERSION,
):
    load_project_dotenv()
    validate_runtime_settings(get_settings(), require_langsmith=require_langsmith)
    return get_runtime_graph(profile=profile, version=version)


def run_recommendation(
    user_input: str,
    *,
    thread_id: str | None = None,
    platform_description: str | None = None,
    uploaded_document_ids: list[str] | None = None,
    require_langsmith: bool = False,
    profile: str = DEFAULT_PROFILE,
    version: Literal["v1", "v2"] = DEFAULT_GRAPH_VERSION,
) -> dict[str, Any]:
    graph = prepare_runtime(require_langsmith=require_langsmith, profile=profile, version=version)
    state = AgentBridgeState(
        messages=[HumanMessage(content=user_input)],
        user_question=user_input,
        platform_description=platform_description,
        uploaded_document_ids=uploaded_document_ids or [],
    )
    return graph.invoke(state, config=make_graph_config(thread_id))


def resume_recommendation(
    answer: str,
    *,
    thread_id: str,
    require_langsmith: bool = False,
    profile: str = DEFAULT_PROFILE,
    version: Literal["v1", "v2"] = DEFAULT_GRAPH_VERSION,
) -> dict[str, Any]:
    graph = prepare_runtime(require_langsmith=require_langsmith, profile=profile, version=version)
    return graph.invoke(Command(resume=answer), config=make_graph_config(thread_id))


def format_response(result: dict[str, Any]) -> str:
    return format_graph_result(result)


def get_pending_interrupt(result: dict[str, Any]) -> dict[str, Any] | None:
    return get_interrupt_payload(result)


def flush_langsmith_traces() -> None:
    try:
        from langsmith import Client

        client = Client()
        if hasattr(client, "flush"):
            client.flush()
    except Exception:
        pass
