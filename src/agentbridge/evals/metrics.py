"""Deterministic, FACT-style entailment, and RACE-style quality metrics."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from agentbridge.evals.pricing import TokenUsage, estimate_cost_usd
from agentbridge.graph.helpers import get_interrupt_payload
from agentbridge.source_urls import normalize_source_url

REQUIRED_SECTIONS = (
    "recommendation",
    "framework comparison",
    "sources",
    "risks",
    "poc metrics",
)

MARKDOWN_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)\s]+)\)")
BARE_URL_RE = re.compile(r"(?<!\()https?://[^\s<>)\]]+")
HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*$", re.MULTILINE)


class EvalCase(BaseModel):
    id: str
    archetype: str
    title: str
    prompt: str
    uploaded_docs: list[str] = Field(default_factory=list)
    expect_interrupt: bool = False
    required_constraints: list[str] = Field(default_factory=list)
    reference_notes: str = ""


class DeterministicMetrics(BaseModel):
    interrupt_expected: bool
    interrupt_triggered: bool
    interrupt_matched: bool
    sections_found: list[str] = Field(default_factory=list)
    sections_score: float = Field(ge=0.0, le=1.0)
    constraint_hits: list[str] = Field(default_factory=list)
    constraint_misses: list[str] = Field(default_factory=list)
    constraint_coverage: float = Field(ge=0.0, le=1.0)
    cited_url_count: int = 0
    valid_cited_url_count: int = 0
    valid_source_citation_rate: float = Field(ge=0.0, le=1.0)
    latency_seconds: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0


class ClaimCitationPair(BaseModel):
    claim: str
    source_url: str


class ClaimExtractionResult(BaseModel):
    claims: list[ClaimCitationPair] = Field(default_factory=list)


class EntailmentJudgment(BaseModel):
    claim: str
    source_url: str
    verdict: Literal["supported", "unsupported", "contradicted"]
    rationale: str = ""


class EntailmentBatchResult(BaseModel):
    judgments: list[EntailmentJudgment] = Field(default_factory=list)


class EntailmentSummary(BaseModel):
    total_claims: int = 0
    supported_claims: int = 0
    unsupported_claims: int = 0
    contradicted_claims: int = 0
    citation_precision: float = Field(default=1.0, ge=0.0, le=1.0)
    effective_citations: int = 0
    judgments: list[EntailmentJudgment] = Field(default_factory=list)


class QualityRubricScore(BaseModel):
    client_constraint_fit: int = Field(ge=1, le=5)
    evidence_grounding: int = Field(ge=1, le=5)
    comparison_tradeoff_depth: int = Field(ge=1, le=5)
    risk_specificity: int = Field(ge=1, le=5)
    poc_measurability: int = Field(ge=1, le=5)
    rationale: str = ""

    @property
    def total_score(self) -> int:
        return (
            self.client_constraint_fit
            + self.evidence_grounding
            + self.comparison_tradeoff_depth
            + self.risk_specificity
            + self.poc_measurability
        )


class CaseEvalResult(BaseModel):
    case_id: str
    archetype: str
    variant: str
    deterministic: DeterministicMetrics
    entailment: EntailmentSummary | None = None
    quality: QualityRubricScore | None = None
    quality_total: int | None = None
    verification_report: dict[str, Any] | None = None
    report_preview: str = ""
    sources_used: list[dict[str, Any]] = Field(default_factory=list)
    error: str | None = None


class VariantSummary(BaseModel):
    variant: str
    total_cases: int
    report_cases: int
    interrupt_cases: int
    interrupt_accuracy: float
    mean_quality_score: float | None = None
    mean_citation_precision: float | None = None
    mean_effective_citations: float | None = None
    mean_constraint_coverage: float
    mean_valid_citation_rate: float
    mean_sections_score: float
    p50_latency_seconds: float
    p95_latency_seconds: float
    mean_total_tokens: float
    mean_cost_usd: float


def load_dataset(path: str | Path) -> list[EvalCase]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [EvalCase.model_validate(item) for item in raw]


def extract_markdown_sections(text: str) -> list[str]:
    if not text:
        return []
    found: list[str] = []
    for match in HEADING_RE.finditer(text):
        heading = match.group(1).strip().lower()
        if heading not in found:
            found.append(heading)
    return found


def extract_cited_urls(text: str) -> list[str]:
    """Extract canonical HTTP(S) URLs and internal doc:// citations from Markdown."""
    if not text:
        return []

    seen: set[str] = set()
    urls: list[str] = []

    def _record(raw_url: str) -> None:
        cleaned = raw_url.strip().rstrip(".,;:")
        if cleaned.startswith("doc://"):
            if cleaned not in seen:
                seen.add(cleaned)
                urls.append(cleaned)
            return
        normalized = normalize_source_url(cleaned)
        if normalized and normalized not in seen:
            seen.add(normalized)
            urls.append(normalized)

    for match in MARKDOWN_LINK_RE.finditer(text):
        _record(match.group(1))
    for match in BARE_URL_RE.finditer(text):
        _record(match.group(0))

    return urls


def compute_deterministic_metrics(
    case: EvalCase,
    result: dict[str, Any],
    *,
    latency_seconds: float,
    token_usage: TokenUsage | None = None,
    fallback_model: str = "gpt-6-luna",
) -> DeterministicMetrics:
    token_usage = token_usage or TokenUsage()
    interrupt_triggered = get_interrupt_payload(result) is not None
    interrupt_matched = interrupt_triggered == case.expect_interrupt

    report = str(result.get("final_recommendation") or result.get("final_answer") or "")
    sections_found = extract_markdown_sections(report)
    matched_sections = [s for s in REQUIRED_SECTIONS if any(s in found for found in sections_found)]
    sections_score = (
        1.0 if case.expect_interrupt and interrupt_triggered else len(matched_sections) / len(REQUIRED_SECTIONS)
    )

    lower_report = report.lower()
    hits = [c for c in case.required_constraints if c.lower() in lower_report]
    misses = [c for c in case.required_constraints if c.lower() not in lower_report]
    if not case.required_constraints:
        constraint_coverage = 1.0 if interrupt_matched else 0.0
    else:
        constraint_coverage = len(hits) / len(case.required_constraints)

    cited_urls = extract_cited_urls(report)
    known_urls: set[str] = set()
    for src in result.get("research_sources") or []:
        raw_url = src.get("url") if isinstance(src, dict) else None
        if isinstance(raw_url, str):
            if raw_url.startswith("doc://"):
                known_urls.add(raw_url)
            else:
                norm = normalize_source_url(raw_url)
                if norm:
                    known_urls.add(norm)
    for chunk in result.get("client_doc_excerpts") or []:
        if isinstance(chunk, dict) and isinstance(chunk.get("citation"), str):
            known_urls.add(chunk["citation"])

    valid_cited = [url for url in cited_urls if url in known_urls]
    if case.expect_interrupt and interrupt_triggered:
        valid_rate = 1.0
    elif not cited_urls:
        valid_rate = 0.0
    else:
        valid_rate = len(valid_cited) / len(cited_urls)

    return DeterministicMetrics(
        interrupt_expected=case.expect_interrupt,
        interrupt_triggered=interrupt_triggered,
        interrupt_matched=interrupt_matched,
        sections_found=sections_found,
        sections_score=round(sections_score, 4),
        constraint_hits=hits,
        constraint_misses=misses,
        constraint_coverage=round(constraint_coverage, 4),
        cited_url_count=len(cited_urls),
        valid_cited_url_count=len(valid_cited),
        valid_source_citation_rate=round(valid_rate, 4),
        latency_seconds=round(latency_seconds, 3),
        input_tokens=token_usage.input_tokens,
        output_tokens=token_usage.output_tokens,
        total_tokens=token_usage.total_tokens,
        estimated_cost_usd=estimate_cost_usd(token_usage, fallback_model=fallback_model),
    )


CLAIM_EXTRACTION_PROMPT = """
Extract up to 12 concise, atomic factual claims about AI frameworks or client architecture from the report
that are paired with an explicit cited URL (http/https or doc://).
Ignore section headings and generic advice without a factual assertion.
Use the exact URL as cited in the report.
"""

ENTAILMENT_JUDGE_PROMPT = """
You are a strict FACT citation-entailment verifier.
For each (claim, source_url) pair, compare the claim ONLY against the provided source excerpt for that URL.
- Mark "supported" ONLY if the source text clearly entails the claim.
- Mark "contradicted" if the source text says the opposite.
- Mark "unsupported" if the source text is missing, unrelated, or does not contain enough evidence to entail the claim.
Be strict: fluency or plausibility does NOT count as support.
"""

RACE_QUALITY_JUDGE_PROMPT = """
You are an expert AI architecture reviewer scoring a framework recommendation report on 5 criteria (1-5 each, max 25):
1. client_constraint_fit: Does the recommendation directly respect the client's stack, team size, compliance,
   hosting, and budget?
2. evidence_grounding: Are claims concrete, up-to-date, and backed by cited sources without vague hand-waving?
3. comparison_tradeoff_depth: Does the comparison table and prose clearly articulate real trade-offs among frameworks?
4. risk_specificity: Are the risks concrete and tailored to this client's architecture rather than generic boilerplate?
5. poc_measurability: Are PoC metrics concrete with numeric targets and realistic methods for a 2-4 week PoC?
Return integer scores 1-5 and a brief rationale.
"""


def evaluate_claim_entailment(
    report: str,
    sources: list[dict[str, Any]],
    *,
    judge_llm: Any,
    client_doc_excerpts: list[dict[str, Any]] | None = None,
    max_claims: int = 12,
) -> EntailmentSummary:
    """FACT-style claim-level citation entailment evaluation."""
    if not report.strip():
        return EntailmentSummary(total_claims=0, citation_precision=0.0)

    extractor = judge_llm.with_structured_output(ClaimExtractionResult)
    extracted = extractor.invoke(
        [
            SystemMessage(content=CLAIM_EXTRACTION_PROMPT),
            HumanMessage(content=f"Report:\n{report}"),
        ]
    )
    claims = extracted.claims[:max_claims]
    if not claims:
        return EntailmentSummary(total_claims=0, citation_precision=0.0)

    source_text_by_url: dict[str, str] = {}
    for src in sources:
        raw_url = src.get("url", "")
        norm = raw_url if raw_url.startswith("doc://") else (normalize_source_url(raw_url) or "")
        if not norm:
            continue
        excerpt = src.get("content_excerpt") or src.get("summary") or ""
        source_text_by_url[norm] = str(excerpt)[:3000]

    for doc in client_doc_excerpts or []:
        citation = doc.get("citation")
        if isinstance(citation, str) and citation:
            source_text_by_url[citation] = str(doc.get("text") or "")[:3000]

    evidence_payload = []
    for item in claims:
        raw_url = item.source_url.strip()
        norm = raw_url if raw_url.startswith("doc://") else (normalize_source_url(raw_url) or raw_url)
        evidence_payload.append(
            {
                "claim": item.claim,
                "source_url": norm,
                "source_text": source_text_by_url.get(norm, "<SOURCE NOT FOUND IN RETRIEVED EVIDENCE>"),
            }
        )

    verifier = judge_llm.with_structured_output(EntailmentBatchResult)
    verified = verifier.invoke(
        [
            SystemMessage(content=ENTAILMENT_JUDGE_PROMPT),
            HumanMessage(content=json.dumps(evidence_payload, ensure_ascii=False, indent=2)),
        ]
    )

    judgments = verified.judgments
    supported = sum(1 for j in judgments if j.verdict == "supported")
    unsupported = sum(1 for j in judgments if j.verdict == "unsupported")
    contradicted = sum(1 for j in judgments if j.verdict == "contradicted")
    total = len(judgments)
    precision = (supported / total) if total else 0.0
    effective_urls = {j.source_url for j in judgments if j.verdict == "supported"}

    return EntailmentSummary(
        total_claims=total,
        supported_claims=supported,
        unsupported_claims=unsupported,
        contradicted_claims=contradicted,
        citation_precision=round(precision, 4),
        effective_citations=len(effective_urls),
        judgments=judgments,
    )


def evaluate_report_quality(
    case: EvalCase,
    report: str,
    *,
    judge_llm: Any,
) -> QualityRubricScore:
    """RACE-style 5-metric (25-point) report quality rubric."""
    scorer = judge_llm.with_structured_output(QualityRubricScore)
    return scorer.invoke(
        [
            SystemMessage(content=RACE_QUALITY_JUDGE_PROMPT),
            HumanMessage(
                content=(
                    f"Client Brief:\n{case.prompt}\n\n"
                    f"Required Constraints: {case.required_constraints}\n"
                    f"Reference Notes: {case.reference_notes}\n\n"
                    f"Generated Report:\n{report}"
                )
            ),
        ]
    )


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 3)


def aggregate_variant_results(variant: str, results: list[CaseEvalResult]) -> VariantSummary:
    if not results:
        return VariantSummary(
            variant=variant,
            total_cases=0,
            report_cases=0,
            interrupt_cases=0,
            interrupt_accuracy=0.0,
            mean_constraint_coverage=0.0,
            mean_valid_citation_rate=0.0,
            mean_sections_score=0.0,
            p50_latency_seconds=0.0,
            p95_latency_seconds=0.0,
            mean_total_tokens=0.0,
            mean_cost_usd=0.0,
        )

    interrupt_cases = [r for r in results if r.deterministic.interrupt_expected]
    report_cases = [r for r in results if not r.deterministic.interrupt_expected]

    interrupt_acc = (
        sum(1 for r in interrupt_cases if r.deterministic.interrupt_matched) / len(interrupt_cases)
        if interrupt_cases
        else 1.0
    )

    quality_scores = [r.quality_total for r in report_cases if r.quality_total is not None]
    entailment_precisions = [r.entailment.citation_precision for r in report_cases if r.entailment is not None]
    effective_cites = [r.entailment.effective_citations for r in report_cases if r.entailment is not None]

    target_for_report = report_cases or results
    latencies = [r.deterministic.latency_seconds for r in results]

    return VariantSummary(
        variant=variant,
        total_cases=len(results),
        report_cases=len(report_cases),
        interrupt_cases=len(interrupt_cases),
        interrupt_accuracy=round(interrupt_acc, 4),
        mean_quality_score=round(sum(quality_scores) / len(quality_scores), 2) if quality_scores else None,
        mean_citation_precision=(
            round(sum(entailment_precisions) / len(entailment_precisions), 4) if entailment_precisions else None
        ),
        mean_effective_citations=(
            round(sum(effective_cites) / len(effective_cites), 2) if effective_cites else None
        ),
        mean_constraint_coverage=round(
            sum(r.deterministic.constraint_coverage for r in target_for_report) / len(target_for_report), 4
        ),
        mean_valid_citation_rate=round(
            sum(r.deterministic.valid_source_citation_rate for r in target_for_report) / len(target_for_report), 4
        ),
        mean_sections_score=round(
            sum(r.deterministic.sections_score for r in target_for_report) / len(target_for_report), 4
        ),
        p50_latency_seconds=_percentile(latencies, 50),
        p95_latency_seconds=_percentile(latencies, 95),
        mean_total_tokens=round(sum(r.deterministic.total_tokens for r in results) / len(results), 1),
        mean_cost_usd=round(sum(r.deterministic.estimated_cost_usd for r in results) / len(results), 5),
    )


def render_markdown_summary(summaries: list[VariantSummary]) -> str:
    """Render a README-ready Markdown benchmark comparison table."""
    lines = [
        (
            "| Variant | Quality (/25) | Citation Precision | Valid URLs | Constraint Fit "
            "| HITL Acc | p50 Latency | p95 Latency | Avg Tokens | Avg Cost |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        quality = f"{s.mean_quality_score:.2f}" if s.mean_quality_score is not None else "—"
        precision = f"{s.mean_citation_precision * 100:.1f}%" if s.mean_citation_precision is not None else "—"
        valid_urls = f"{s.mean_valid_citation_rate * 100:.1f}%"
        constraints = f"{s.mean_constraint_coverage * 100:.1f}%"
        hitl = f"{s.interrupt_accuracy * 100:.0f}%"
        lines.append(
            f"| `{s.variant}` | {quality} | {precision} | {valid_urls} | {constraints} | {hitl} "
            f"| {s.p50_latency_seconds:.1f}s | {s.p95_latency_seconds:.1f}s "
            f"| {s.mean_total_tokens:,.0f} | ${s.mean_cost_usd:.4f} |"
        )
    return "\n".join(lines)
