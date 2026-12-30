from types import SimpleNamespace

from agentbridge.config import get_project_root
from agentbridge.evals.metrics import (
    CaseEvalResult,
    ClaimCitationPair,
    ClaimExtractionResult,
    EntailmentBatchResult,
    EntailmentJudgment,
    EvalCase,
    QualityRubricScore,
    aggregate_variant_results,
    compute_deterministic_metrics,
    extract_cited_urls,
    extract_markdown_sections,
    load_dataset,
    render_markdown_summary,
)
from agentbridge.evals.pricing import TokenUsage, estimate_cost_usd
from agentbridge.evals.runner import TokenUsageCallback, evaluate_variant


def test_golden_dataset_loads_with_25_cases_and_valid_fixtures():
    root = get_project_root()
    cases = load_dataset(root / "evals" / "dataset.json")
    assert len(cases) == 25
    assert sum(1 for c in cases if c.expect_interrupt) == 5
    for case in cases:
        for rel_doc in case.uploaded_docs:
            assert (root / rel_doc).is_file(), f"Missing fixture: {rel_doc}"


def test_token_usage_and_cost_estimation():
    usage = TokenUsage()
    usage.add(model="gpt-6-luna", input_tokens=100_000, output_tokens=20_000, cached_input_tokens=50_000)
    usage.add(model="gpt-6.2-sol", input_tokens=10_000, output_tokens=5_000)
    # luna: (50k*0.10 + 50k*0.01 + 20k*0.50)/1e6 = 0.0155
    # sol:  (10k*2.00 + 5k*10.00)/1e6 = 0.0700
    assert estimate_cost_usd(usage) == 0.0855


def test_deterministic_metrics_and_markdown_table():
    case = EvalCase(
        id="t1",
        archetype="multi_agent_hitl",
        title="Test",
        prompt="Python AWS PostgreSQL",
        required_constraints=["Python", "AWS", "PostgreSQL"],
    )
    report = (
        "## Recommendation\nUse LangGraph for Python on AWS with PostgreSQL.\n\n"
        "## Framework comparison\n| Framework | Score |\n|---|---:|\n\n"
        "## Sources\n- **[Docs](https://docs.langchain.com/langgraph)** - official.\n\n"
        "## Risks\n- **Risk:** complexity\n\n"
        "## PoC metrics\n- p95 < 10s"
    )
    usage = TokenUsage()
    usage.add(model="gpt-6-luna", input_tokens=2000, output_tokens=800)
    det = compute_deterministic_metrics(
        case,
        {
            "final_recommendation": report,
            "research_sources": [{"url": "https://docs.langchain.com/langgraph"}],
        },
        latency_seconds=4.2,
        token_usage=usage,
    )

    assert det.sections_score == 1.0
    assert det.constraint_coverage == 1.0
    assert det.valid_source_citation_rate == 1.0
    assert extract_cited_urls(report) == ["https://docs.langchain.com/langgraph"]
    assert "recommendation" in extract_markdown_sections(report)

    summary = aggregate_variant_results(
        "v2-balanced",
        [CaseEvalResult(case_id="t1", archetype="multi_agent_hitl", variant="v2-balanced", deterministic=det)],
    )
    table = render_markdown_summary([summary])
    assert "`v2-balanced`" in table
    assert "100.0%" in table


def test_evaluate_variant_with_fake_runner_and_judge():
    case = EvalCase(
        id="fake-1",
        archetype="multi_agent_hitl",
        title="Fake",
        prompt="Python AWS",
        required_constraints=["Python", "AWS"],
    )

    class FakeJudge:
        def with_structured_output(self, schema):
            class _Bound:
                def invoke(self, messages):
                    if schema is ClaimExtractionResult:
                        return ClaimExtractionResult(
                            claims=[
                                ClaimCitationPair(
                                    claim="LangGraph supports checkpoints",
                                    source_url="https://docs.langchain.com/langgraph",
                                )
                            ]
                        )
                    if schema is EntailmentBatchResult:
                        return EntailmentBatchResult(
                            judgments=[
                                EntailmentJudgment(
                                    claim="LangGraph supports checkpoints",
                                    source_url="https://docs.langchain.com/langgraph",
                                    verdict="supported",
                                )
                            ]
                        )
                    if schema is QualityRubricScore:
                        return QualityRubricScore(
                            client_constraint_fit=5,
                            evidence_grounding=5,
                            comparison_tradeoff_depth=4,
                            risk_specificity=5,
                            poc_measurability=5,
                            rationale="Strong grounded report.",
                        )
                    raise AssertionError(schema)

            return _Bound()

    def fake_runner(eval_case, callbacks, repo_root):
        cb = callbacks[0]
        assert isinstance(cb, TokenUsageCallback)
        cb.on_llm_end(
            SimpleNamespace(
                llm_output={"model_name": "gpt-6-luna"},
                generations=[
                    [
                        SimpleNamespace(
                            message=SimpleNamespace(
                                usage_metadata={"input_tokens": 1200, "output_tokens": 400},
                                response_metadata={"model_name": "gpt-6-luna"},
                            )
                        )
                    ]
                ],
            )
        )
        return {
            "final_recommendation": (
                "## Recommendation\nUse LangGraph for Python on AWS.\n\n"
                "## Framework comparison\n| Framework | Score |\n|---|---:|\n\n"
                "## Sources\n- **[LangGraph](https://docs.langchain.com/langgraph)** - Checkpoints.\n\n"
                "## Risks\n- **Risk:** Complexity\n\n"
                "## PoC metrics\n- p95 < 5s"
            ),
            "research_sources": [
                {
                    "url": "https://docs.langchain.com/langgraph",
                    "content_excerpt": "LangGraph supports durable checkpoints.",
                }
            ],
        }

    results, summary = evaluate_variant(
        "v2-fast",
        [case],
        judge_llm=FakeJudge(),
        runner_fn=fake_runner,
    )
    assert len(results) == 1
    assert summary.mean_quality_score == 24.0
    assert summary.mean_citation_precision == 1.0
    assert summary.mean_total_tokens == 1600.0
