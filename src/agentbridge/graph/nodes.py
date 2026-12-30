"""LangGraph node construction for AgentBridge v1 and v2."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.types import Send, interrupt

from agentbridge.config import (
    CITATION_PRECISION_THRESHOLD,
    MAX_FETCHED_PAGES_PER_WORKER,
    MAX_RESEARCH_WORKERS,
    MAX_SEARCH_CALLS,
    MAX_VERIFICATION_RETRIES,
)
from agentbridge.graph.helpers import (
    as_compact_json,
    get_search_tool_calls,
    get_search_tool_outputs,
    get_user_question,
    resume_value_to_text,
)
from agentbridge.llm import ModelRouter, wrap_single_llm
from agentbridge.prompts import (
    CLAIM_VERIFIER_SYSTEM_PROMPT,
    CLIENT_CONTEXT_SYSTEM_PROMPT,
    COMPARISON_SYSTEM_PROMPT,
    FRAMEWORK_ANALYST_SYSTEM_PROMPT,
    INPUT_CHECK_SYSTEM_PROMPT,
    RECOMMENDATION_WRITER_SYSTEM_PROMPT,
    RESEARCH_FACT_SYSTEM_PROMPT,
    RESEARCH_PLANNER_SYSTEM_PROMPT,
    RESEARCH_TOOL_SYSTEM_PROMPT,
)
from agentbridge.rag.ingest import ingest_documents
from agentbridge.rag.retriever import retrieve_relevant_chunks
from agentbridge.research import merge_worker_evidence, validate_research_evidence
from agentbridge.schemas import (
    AgentBridgeState,
    ClientContextResult,
    FrameworkComparison,
    FrameworkProfilesResult,
    FrameworkResearchResult,
    InputCheckResult,
    ResearchPlanResult,
    VerificationResult,
)
from agentbridge.tools.fetcher import PageCache, enrich_sources_with_excerpts
from agentbridge.tools.search import SearchClient, search_sources


@dataclass(slots=True)
class GraphNodes:
    doc_ingest: Any
    input_check: Any
    client_context_extractor: Any
    framework_research: Any
    research_planner: Any
    research_worker: Any
    evidence_reducer: Any
    framework_analyst: Any
    comparison: Any
    recommendation_writer: Any
    claim_verifier: Any


def route_after_input_check(state: AgentBridgeState) -> str:
    return "ready" if state.input_check_passed else "needs_more_context"


def route_after_framework_research(state: AgentBridgeState) -> str:
    last_message = state.messages[-1] if state.messages else None
    if get_search_tool_calls(last_message, limit=1):
        return "research_tools"
    return "framework_analyst"


def fan_out_research_workers(state: AgentBridgeState) -> list[Send]:
    queries = [q.strip() for q in state.research_queries if isinstance(q, str) and q.strip()][:MAX_RESEARCH_WORKERS]
    if not queries:
        fallback = state.user_question or "AI agent and RAG frameworks official documentation"
        queries = [fallback]
    return [
        Send(
            "research_worker",
            {
                "query": query,
                "client_context": state.client_context or {},
            },
        )
        for query in queries
    ]


def route_after_claim_verifier(state: AgentBridgeState) -> str:
    report = state.verification_report or {}
    needs_revision = bool(report.get("needs_revision", False))
    if needs_revision and state.revision_count <= MAX_VERIFICATION_RETRIES:
        return "revise"
    return "done"


def create_nodes(
    llm: BaseChatModel | ModelRouter,
    search_tool: Any = None,
    *,
    search_client: SearchClient | None = None,
    page_fetcher: Callable[[str], str | None] | None = None,
    page_cache: PageCache | None = None,
) -> GraphNodes:
    router = llm if isinstance(llm, ModelRouter) else wrap_single_llm(llm)

    input_check_model = router.for_node("input_check").with_structured_output(InputCheckResult)
    client_context_model = router.for_node("client_context_extractor").with_structured_output(ClientContextResult)
    research_planner_model = router.for_node("research_planner").with_structured_output(ResearchPlanResult)
    research_tool_model = (
        router.for_node("framework_research").bind_tools([search_tool]) if search_tool is not None else None
    )
    research_result_model = router.for_node("research_worker").with_structured_output(FrameworkResearchResult)
    framework_analyst_model = router.for_node("framework_analyst").with_structured_output(FrameworkProfilesResult)
    comparison_model = router.for_node("comparison").with_structured_output(FrameworkComparison)
    writer_llm = router.for_node("recommendation_writer")
    verifier_model = router.for_node("claim_verifier").with_structured_output(VerificationResult)

    def doc_ingest_node(state: AgentBridgeState) -> dict[str, Any]:
        if not state.uploaded_document_ids:
            return {"client_doc_excerpts": []}
        chunks = ingest_documents(state.uploaded_document_ids)
        if not chunks:
            return {"client_doc_excerpts": []}
        query = (
            f"{state.user_question or get_user_question(state) or ''} "
            f"{state.platform_description or ''} "
            "architecture stack compliance security latency budget team workflow constraints"
        ).strip()
        excerpts = retrieve_relevant_chunks(query, chunks, top_k=6)
        return {"client_doc_excerpts": excerpts}

    def input_check_node(state: AgentBridgeState) -> dict[str, Any]:
        user_input = get_user_question(state) or ""
        platform_context = state.platform_description or ""
        doc_excerpts_block = as_compact_json(state.client_doc_excerpts) if state.client_doc_excerpts else "<none>"

        while True:
            result = input_check_model.invoke(
                [
                    SystemMessage(content=INPUT_CHECK_SYSTEM_PROMPT),
                    HumanMessage(
                        content=(
                            f"User input:\n{user_input}\n\n"
                            f"Known platform context:\n{platform_context or '<none>'}\n\n"
                            f"Uploaded document ids: {state.uploaded_document_ids}\n\n"
                            f"Retrieved client document excerpts:\n{doc_excerpts_block}"
                        )
                    ),
                ]
            )

            if result.can_continue:
                return {
                    "user_question": result.user_question or user_input,
                    "platform_description": result.platform_description or platform_context,
                    "input_check_passed": True,
                    "missing_items": [],
                    "clarification_questions": [],
                }

            questions = result.clarification_questions[:5] or [
                "Can you describe the client, tech stack, data sources, constraints, and target agent workflow?"
            ]
            human_answer = interrupt(
                {
                    "type": "input_check_missing_information",
                    "message": "I need more information before starting the analysis.",
                    "missing_items": result.missing_items,
                    "questions": questions,
                }
            )

            user_input = f"{user_input}\n\nUser clarification:\n{resume_value_to_text(human_answer)}"

    def client_context_extractor_node(state: AgentBridgeState) -> dict[str, Any]:
        doc_excerpts_block = as_compact_json(state.client_doc_excerpts) if state.client_doc_excerpts else "<none>"
        result = client_context_model.invoke(
            [
                SystemMessage(content=CLIENT_CONTEXT_SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        f"Framework question:\n{state.user_question or get_user_question(state) or ''}\n\n"
                        f"Client/platform context:\n{state.platform_description or '<none>'}\n\n"
                        f"Uploaded document ids: {state.uploaded_document_ids}\n\n"
                        f"Retrieved client document excerpts:\n{doc_excerpts_block}"
                    )
                ),
            ]
        )
        return {"client_context": result.model_dump()}

    # Legacy v1 research node (kept for v1 vs v2 benchmarking & compatibility).
    def framework_research_node(state: AgentBridgeState) -> dict[str, Any]:
        tool_outputs = get_search_tool_outputs(state.messages)[-MAX_SEARCH_CALLS:]
        if not tool_outputs:
            if research_tool_model is None:
                raise RuntimeError("search_tool is required for v1 framework_research_node.")
            tool_request = research_tool_model.invoke(
                [
                    SystemMessage(content=RESEARCH_TOOL_SYSTEM_PROMPT),
                    HumanMessage(
                        content=(
                            f"Client context:\n{as_compact_json(state.client_context or {})}\n\n"
                            "Call search_web with the queries you need. Use at most 2 calls."
                        )
                    ),
                ]
            )
            tool_calls = get_search_tool_calls(tool_request, limit=MAX_SEARCH_CALLS)
            if not tool_calls:
                question = state.user_question or "AI agent and RAG frameworks official documentation"
                tool_calls = [{"name": "search_web", "args": {"query": question}, "id": "fallback-search"}]
            tool_request = AIMessage(content=tool_request.content, tool_calls=tool_calls)
            return {"messages": [tool_request]}

        research_result = research_result_model.invoke(
            [
                SystemMessage(content=RESEARCH_FACT_SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        f"Client context:\n{as_compact_json(state.client_context or {})}\n\n"
                        f"search_web tool outputs:\n{as_compact_json(tool_outputs)}"
                    )
                ),
            ]
        )

        evidence = validate_research_evidence(research_result)
        evidence["research_queries"] = evidence["research_queries"][:MAX_SEARCH_CALLS]
        return evidence

    # v2 parallel research planner
    def research_planner_node(state: AgentBridgeState) -> dict[str, Any]:
        plan = research_planner_model.invoke(
            [
                SystemMessage(content=RESEARCH_PLANNER_SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        f"User question:\n{state.user_question or ''}\n\n"
                        f"Client context:\n{as_compact_json(state.client_context or {})}"
                    )
                ),
            ]
        )
        queries = [q.strip() for q in plan.queries if isinstance(q, str) and q.strip()][:MAX_RESEARCH_WORKERS]
        if not queries:
            queries = [state.user_question or "AI agent frameworks official documentation"]
        return {"research_queries": queries}

    # v2 parallel research worker (invoked via LangGraph Send)
    def research_worker_node(payload: dict[str, Any]) -> dict[str, Any]:
        query = str(payload.get("query", "")).strip()
        client_context = payload.get("client_context") or {}
        if not query:
            return {"worker_sources": [], "worker_facts": []}

        try:
            raw_sources = search_sources(query, search_client=search_client)
            if not raw_sources:
                broader = " ".join(query.split()[:5])
                if broader and broader != query:
                    raw_sources = search_sources(broader, search_client=search_client)
        except Exception:
            return {"worker_sources": [], "worker_facts": []}

        if not raw_sources:
            return {"worker_sources": [], "worker_facts": []}

        cache = page_cache if page_cache is not None else (PageCache() if page_fetcher is None else None)
        enriched_sources = enrich_sources_with_excerpts(
            raw_sources,
            max_fetch=MAX_FETCHED_PAGES_PER_WORKER,
            cache=cache,
            fetcher=page_fetcher,
        )
        excerpt_by_url = {
            src["url"]: src["content_excerpt"]
            for src in enriched_sources
            if src.get("url") and src.get("content_excerpt")
        }

        research_result = research_result_model.invoke(
            [
                SystemMessage(content=RESEARCH_FACT_SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        f"Search query: {query}\n\n"
                        f"Client context:\n{as_compact_json(client_context)}\n\n"
                        f"Search results & fetched page excerpts:\n{as_compact_json(enriched_sources)}"
                    )
                ),
            ]
        )

        validated = validate_research_evidence(research_result, excerpt_by_url=excerpt_by_url)
        return {
            "worker_sources": validated["research_sources"],
            "worker_facts": validated["raw_framework_facts"],
        }

    def evidence_reducer_node(state: AgentBridgeState) -> dict[str, Any]:
        return merge_worker_evidence(state.worker_sources, state.worker_facts)

    def framework_analyst_node(state: AgentBridgeState) -> dict[str, Any]:
        compact_sources = [
            {k: v for k, v in src.items() if k != "content_excerpt"} for src in state.research_sources
        ]
        result = framework_analyst_model.invoke(
            [
                SystemMessage(content=FRAMEWORK_ANALYST_SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        f"Client context:\n{as_compact_json(state.client_context or {})}\n\n"
                        f"Research sources:\n{as_compact_json(compact_sources)}\n\n"
                        f"Raw framework facts:\n{as_compact_json(state.raw_framework_facts)}"
                    )
                ),
            ]
        )
        return {"framework_profiles": [profile.model_dump() for profile in result.framework_profiles]}

    def comparison_node(state: AgentBridgeState) -> dict[str, Any]:
        compact_sources = [
            {k: v for k, v in src.items() if k != "content_excerpt"} for src in state.research_sources
        ]
        doc_excerpts_block = as_compact_json(state.client_doc_excerpts) if state.client_doc_excerpts else "<none>"
        result = comparison_model.invoke(
            [
                SystemMessage(content=COMPARISON_SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        f"Client context:\n{as_compact_json(state.client_context or {})}\n\n"
                        f"Client document excerpts:\n{doc_excerpts_block}\n\n"
                        f"Framework profiles:\n{as_compact_json(state.framework_profiles)}\n\n"
                        f"Sources:\n{as_compact_json(compact_sources)}"
                    )
                ),
            ]
        )
        return {"framework_comparison": result.model_dump()}

    def recommendation_writer_node(state: AgentBridgeState) -> dict[str, Any]:
        compact_sources = [
            {k: v for k, v in src.items() if k != "content_excerpt"} for src in state.research_sources
        ]
        doc_excerpts_block = as_compact_json(state.client_doc_excerpts) if state.client_doc_excerpts else "<none>"
        feedback_block = (
            f"\n\nVerifier revision feedback (fix these issues carefully):\n{state.verification_feedback}"
            if state.verification_feedback
            else ""
        )
        response = writer_llm.invoke(
            [
                SystemMessage(content=RECOMMENDATION_WRITER_SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        f"Client context:\n{as_compact_json(state.client_context or {})}\n\n"
                        f"Client document excerpts:\n{doc_excerpts_block}\n\n"
                        f"Research sources:\n{as_compact_json(compact_sources)}\n\n"
                        f"Verified atomic framework facts:\n{as_compact_json(state.raw_framework_facts)}\n\n"
                        f"Framework profiles:\n{as_compact_json(state.framework_profiles)}\n\n"
                        f"Comparison result:\n{as_compact_json(state.framework_comparison or {})}"
                        f"{feedback_block}"
                    )
                ),
            ]
        )

        return {
            "final_recommendation": response.content,
            "final_answer": response.content,
            "messages": [AIMessage(content=response.content)],
        }

    def claim_verifier_node(state: AgentBridgeState) -> dict[str, Any]:
        draft = state.final_recommendation or ""
        if not draft.strip():
            return {
                "verification_report": {
                    "citation_precision": 0.0,
                    "total_claims": 0,
                    "supported_claims": 0,
                    "needs_revision": False,
                },
                "verification_feedback": None,
            }

        evidence_sources = [
            {
                "title": src.get("title", ""),
                "url": src.get("url", ""),
                "summary": src.get("summary", ""),
                "excerpt": (src.get("content_excerpt") or "")[:1800],
            }
            for src in state.research_sources
        ]
        doc_excerpts_block = as_compact_json(state.client_doc_excerpts) if state.client_doc_excerpts else "<none>"

        result = verifier_model.invoke(
            [
                SystemMessage(content=CLAIM_VERIFIER_SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        f"Client context:\n{as_compact_json(state.client_context or {})}\n\n"
                        f"Verified web sources (with fetched excerpts):\n{as_compact_json(evidence_sources)}\n\n"
                        f"Client document excerpts:\n{doc_excerpts_block}\n\n"
                        f"Draft recommendation:\n{draft}"
                    )
                ),
            ]
        )

        total = len(result.claims_checked)
        supported = sum(1 for item in result.claims_checked if item.supported)
        precision = (supported / total) if total else 1.0
        has_gaps = bool(result.unsupported_claims or result.missing_client_constraints)
        needs_revision = (precision < CITATION_PRECISION_THRESHOLD or has_gaps) and (
            state.revision_count < MAX_VERIFICATION_RETRIES
        )

        feedback_parts: list[str] = []
        if result.unsupported_claims:
            feedback_parts.append(
                "Unsupported claims to remove or soften:\n- " + "\n- ".join(result.unsupported_claims)
            )
        if result.missing_client_constraints:
            feedback_parts.append(
                "Missing client constraints to address explicitly:\n- " + "\n- ".join(result.missing_client_constraints)
            )
        if result.revision_instructions:
            feedback_parts.append(f"Guidance: {result.revision_instructions}")

        return {
            "verification_report": {
                "total_claims": total,
                "supported_claims": supported,
                "citation_precision": round(precision, 4),
                "unsupported_claims": result.unsupported_claims,
                "missing_client_constraints": result.missing_client_constraints,
                "needs_revision": needs_revision,
            },
            "verification_feedback": "\n\n".join(feedback_parts) if needs_revision else None,
            "revision_count": state.revision_count + (1 if needs_revision else 0),
        }

    return GraphNodes(
        doc_ingest=doc_ingest_node,
        input_check=input_check_node,
        client_context_extractor=client_context_extractor_node,
        framework_research=framework_research_node,
        research_planner=research_planner_node,
        research_worker=research_worker_node,
        evidence_reducer=evidence_reducer_node,
        framework_analyst=framework_analyst_node,
        comparison=comparison_node,
        recommendation_writer=recommendation_writer_node,
        claim_verifier=claim_verifier_node,
    )
