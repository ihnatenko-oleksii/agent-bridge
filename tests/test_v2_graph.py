from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage

from agentbridge.graph.builder import build_graph
from agentbridge.graph.helpers import make_graph_config
from agentbridge.schemas import (
    AgentBridgeState,
    ClaimVerificationItem,
    ClientContextResult,
    ComparisonItem,
    FrameworkComparison,
    FrameworkProfile,
    FrameworkProfilesResult,
    FrameworkResearchResult,
    InputCheckResult,
    RawFrameworkFact,
    ResearchPlanResult,
    SourceItem,
    VerificationResult,
)


class FakeSearchClient:
    k = 3

    def results(self, query: str):
        return {
            "organic": [
                {
                    "title": "LangGraph Official Docs",
                    "link": "https://docs.langchain.com/langgraph",
                    "snippet": "Stateful graph orchestration with durable checkpoints and HITL.",
                }
            ]
        }


class StructuredStubLLM:
    """Deterministic fake LLM that returns schema-matched outputs and triggers 1 verifier revision."""

    def __init__(self):
        self.writer_calls = 0
        self.verifier_calls = 0

    def with_structured_output(self, schema):
        parent = self

        class _Bound:
            def invoke(self, messages):
                if schema is InputCheckResult:
                    return InputCheckResult(
                        can_continue=True,
                        user_question="Choose framework",
                        platform_description="AWS",
                    )
                if schema is ClientContextResult:
                    return ClientContextResult(
                        company_context="FinPulse",
                        tech_stack=["Python", "PostgreSQL"],
                        hosting_or_deployment=["AWS"],
                        compliance_constraints=["PCI-DSS"],
                        workflow_requirements=["HITL approval > $500"],
                    )
                if schema is ResearchPlanResult:
                    return ResearchPlanResult(queries=["LangGraph Python HITL docs", "PydanticAI Python docs"])
                if schema is FrameworkResearchResult:
                    return FrameworkResearchResult(
                        research_queries=["LangGraph Python HITL docs"],
                        sources=[
                            SourceItem(
                                title="LangGraph Official Docs",
                                url="https://docs.langchain.com/langgraph",
                                summary="Stateful graph orchestration with HITL.",
                                source_type="official_docs",
                                reliability="high",
                            )
                        ],
                        raw_framework_facts=[
                            RawFrameworkFact(
                                framework="LangGraph",
                                fact="Supports durable checkpoints and human-in-the-loop interrupts.",
                                source_url="https://docs.langchain.com/langgraph",
                                reliability="high",
                            )
                        ],
                    )
                if schema is FrameworkProfilesResult:
                    return FrameworkProfilesResult(
                        framework_profiles=[
                            FrameworkProfile(
                                name="LangGraph",
                                main_purpose="Stateful graph orchestration",
                                human_in_the_loop="Built-in interrupt/resume",
                                source_urls=["https://docs.langchain.com/langgraph"],
                            )
                        ]
                    )
                if schema is FrameworkComparison:
                    return FrameworkComparison(
                        comparison=[
                            ComparisonItem(
                                framework="LangGraph",
                                score=23,
                                why_it_fits="Durable HITL checkpoints on Python/PostgreSQL/AWS.",
                                main_tradeoff="More explicit graph boilerplate.",
                                best_for_this_client_if="Durable compliance approvals are mandatory.",
                            )
                        ],
                        winner="LangGraph",
                        decision_reason="Best fit for durable HITL approvals.",
                        confidence="high",
                    )
                if schema is VerificationResult:
                    parent.verifier_calls += 1
                    if parent.verifier_calls == 1:
                        return VerificationResult(
                            claims_checked=[
                                ClaimVerificationItem(
                                    claim="Unsupported claim",
                                    source_url="https://docs.langchain.com/langgraph",
                                    supported=False,
                                )
                            ],
                            unsupported_claims=["Remove unsupported latency claim"],
                            missing_client_constraints=["PCI-DSS"],
                            revision_instructions="Remove unsupported claim and explicitly mention PCI-DSS.",
                        )
                    return VerificationResult(
                        claims_checked=[
                            ClaimVerificationItem(
                                claim="LangGraph supports durable HITL checkpoints",
                                source_url="https://docs.langchain.com/langgraph",
                                supported=True,
                            )
                        ],
                        unsupported_claims=[],
                        missing_client_constraints=[],
                        revision_instructions="",
                    )
                raise AssertionError(f"Unexpected schema: {schema}")

        return _Bound()

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.writer_calls += 1
        if self.writer_calls == 1:
            return AIMessage(content="## Recommendation\nDraft v1 citing [LangGraph](https://docs.langchain.com/langgraph).")
        return AIMessage(
            content=(
                "## Recommendation\nUse LangGraph for PCI-DSS and $500 HITL approval.\n\n"
                "## Framework comparison\n| Framework | Score | Best fit | Main trade-off |\n|---|---:|---|---|\n"
                "| LangGraph | 23 | HITL | Boilerplate |\n\n"
                "## Sources\n- **[LangGraph Official Docs](https://docs.langchain.com/langgraph)** "
                "- HITL checkpoints.\n\n"
                "## Risks\n- **Risk:** Scope drift\n  - **Impact:** Medium\n  - **Mitigation:** Guardrails\n\n"
                "## PoC metrics\n- Latency < 25s measured via p95 traces."
            )
        )


def test_v2_graph_runs_rag_parallel_workers_and_cyclic_verifier(tmp_path: Path):
    rfp = tmp_path / "rfp.md"
    rfp.write_text("# FinPulse\nRequires PCI-DSS and HITL approval above $500 on AWS PostgreSQL.", encoding="utf-8")

    stub_llm = StructuredStubLLM()
    graph = build_graph(
        llm=stub_llm,
        search_client=FakeSearchClient(),
        page_fetcher=lambda url: "LangGraph supports durable checkpoints and HITL interrupts.",
        version="v2",
    )

    state = AgentBridgeState(
        messages=[HumanMessage(content="Recommend a framework for our attached RFP")],
        user_question="Recommend a framework for our attached RFP",
        uploaded_document_ids=[str(rfp)],
    )
    result = graph.invoke(state, config=make_graph_config("test-v2-thread"))

    assert stub_llm.writer_calls == 2
    assert stub_llm.verifier_calls == 2
    assert result["revision_count"] == 1
    assert result["verification_report"]["citation_precision"] == 1.0
    assert len(result["client_doc_excerpts"]) >= 1
    assert result["research_sources"][0]["content_excerpt"].startswith("LangGraph supports durable")
    assert "PCI-DSS" in result["final_recommendation"]
