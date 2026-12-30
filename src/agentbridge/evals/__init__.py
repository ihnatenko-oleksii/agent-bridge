"""Reproducible FACT/RACE evaluation harness for AgentBridge."""

from agentbridge.evals.metrics import (
    CaseEvalResult,
    DeterministicMetrics,
    EntailmentJudgment,
    EntailmentSummary,
    EvalCase,
    QualityRubricScore,
    VariantSummary,
    aggregate_variant_results,
    compute_deterministic_metrics,
    evaluate_claim_entailment,
    evaluate_report_quality,
    extract_cited_urls,
    extract_markdown_sections,
    load_dataset,
    render_markdown_summary,
)
from agentbridge.evals.pricing import MODEL_PRICING_PER_1M, TokenUsage, estimate_cost_usd

__all__ = [
    "CaseEvalResult",
    "DeterministicMetrics",
    "EntailmentJudgment",
    "EntailmentSummary",
    "EvalCase",
    "MODEL_PRICING_PER_1M",
    "QualityRubricScore",
    "TokenUsage",
    "VariantSummary",
    "aggregate_variant_results",
    "compute_deterministic_metrics",
    "estimate_cost_usd",
    "evaluate_claim_entailment",
    "evaluate_report_quality",
    "extract_cited_urls",
    "extract_markdown_sections",
    "load_dataset",
    "render_markdown_summary",
]
