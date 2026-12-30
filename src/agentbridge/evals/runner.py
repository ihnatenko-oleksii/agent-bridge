"""Benchmark runner for comparing AgentBridge variants on the golden dataset."""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import HumanMessage, SystemMessage

from agentbridge.config import DEFAULT_MODEL, get_project_root, get_settings, load_project_dotenv
from agentbridge.evals.metrics import (
    CaseEvalResult,
    EvalCase,
    VariantSummary,
    aggregate_variant_results,
    compute_deterministic_metrics,
    evaluate_claim_entailment,
    evaluate_report_quality,
    load_dataset,
    render_markdown_summary,
)
from agentbridge.evals.pricing import TokenUsage
from agentbridge.graph.builder import build_graph
from agentbridge.graph.helpers import make_graph_config
from agentbridge.llm import build_llm, build_model_router
from agentbridge.prompts import RECOMMENDATION_WRITER_SYSTEM_PROMPT
from agentbridge.schemas import AgentBridgeState

SUPPORTED_VARIANTS = ("baseline", "v1", "v2-fast", "v2-balanced", "v2-quality")


class TokenUsageCallback(BaseCallbackHandler):
    """Captures exact per-model token usage from LangChain LLM calls."""

    def __init__(self, fallback_model: str = DEFAULT_MODEL) -> None:
        super().__init__()
        self.fallback_model = fallback_model
        self.usage = TokenUsage()

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        llm_output = getattr(response, "llm_output", None) or {}
        model_name = llm_output.get("model_name") or self.fallback_model

        recorded_from_generations = False
        for gen_list in getattr(response, "generations", None) or []:
            for gen in gen_list:
                msg = getattr(gen, "message", None)
                meta = getattr(msg, "usage_metadata", None) if msg is not None else None
                resp_meta = getattr(msg, "response_metadata", None) if msg is not None else None
                if isinstance(resp_meta, dict) and resp_meta.get("model_name"):
                    model_name = str(resp_meta["model_name"])
                if isinstance(meta, dict) and (meta.get("input_tokens") or meta.get("output_tokens")):
                    details = meta.get("input_token_details") or {}
                    self.usage.add(
                        model=model_name,
                        input_tokens=int(meta.get("input_tokens") or 0),
                        output_tokens=int(meta.get("output_tokens") or 0),
                        cached_input_tokens=int(details.get("cache_read") or 0),
                    )
                    recorded_from_generations = True

        if not recorded_from_generations and isinstance(llm_output.get("token_usage"), dict):
            tu = llm_output["token_usage"]
            prompt_details = tu.get("prompt_tokens_details") or {}
            self.usage.add(
                model=model_name,
                input_tokens=int(tu.get("prompt_tokens") or 0),
                output_tokens=int(tu.get("completion_tokens") or 0),
                cached_input_tokens=int(prompt_details.get("cached_tokens") or 0),
            )


def _resolve_doc_paths(doc_paths: list[str], repo_root: Path) -> list[str]:
    resolved: list[str] = []
    for raw in doc_paths:
        path = Path(raw)
        if not path.is_absolute():
            path = repo_root / path
        resolved.append(str(path))
    return resolved


def run_single_prompt_baseline(
    case: EvalCase,
    *,
    llm: Any,
    callbacks: list[Any] | None = None,
) -> dict[str, Any]:
    """Direct single-prompt LLM call without search, RAG, HITL, or verification."""
    response = llm.invoke(
        [
            SystemMessage(content=RECOMMENDATION_WRITER_SYSTEM_PROMPT),
            HumanMessage(content=case.prompt),
        ],
        config={"callbacks": callbacks or []},
    )
    content = getattr(response, "content", str(response))
    return {
        "final_recommendation": content,
        "final_answer": content,
        "research_sources": [],
    }


def build_variant_runner(variant: str):
    """Build the graph or callable for a named benchmark variant."""
    if variant == "baseline":
        effort = "none" if DEFAULT_MODEL.startswith("gpt-6") else None
        llm = build_llm(model=DEFAULT_MODEL, reasoning_effort=effort)
        return lambda case, callbacks, repo_root: run_single_prompt_baseline(case, llm=llm, callbacks=callbacks)

    if variant == "v1":
        effort = "none" if DEFAULT_MODEL.startswith("gpt-6") else None
        graph = build_graph(llm=build_llm(model=DEFAULT_MODEL, reasoning_effort=effort), version="v1")
    elif variant == "v2-fast":
        graph = build_graph(model_router=build_model_router("fast"), version="v2")
    elif variant == "v2-balanced":
        graph = build_graph(model_router=build_model_router("balanced"), version="v2")
    elif variant == "v2-quality":
        graph = build_graph(model_router=build_model_router("quality"), version="v2")
    else:
        raise ValueError(f"Unsupported variant: {variant}. Expected one of {SUPPORTED_VARIANTS}.")

    def _invoke(case: EvalCase, callbacks: list[Any], repo_root: Path) -> dict[str, Any]:
        doc_paths = _resolve_doc_paths(case.uploaded_docs, repo_root)
        state = AgentBridgeState(
            messages=[HumanMessage(content=case.prompt)],
            user_question=case.prompt,
            uploaded_document_ids=doc_paths,
        )
        cfg = make_graph_config(thread_id=f"eval-{variant}-{case.id}")
        cfg["callbacks"] = callbacks
        return graph.invoke(state, config=cfg)

    return _invoke


def evaluate_variant(
    variant: str,
    cases: list[EvalCase],
    *,
    repo_root: Path | None = None,
    judge_llm: Any = None,
    skip_llm_judge: bool = False,
    runner_fn: Any = None,
) -> tuple[list[CaseEvalResult], VariantSummary]:
    repo_root = repo_root or get_project_root()
    runner_fn = runner_fn or build_variant_runner(variant)

    results: list[CaseEvalResult] = []
    for case in cases:
        cb = TokenUsageCallback(fallback_model=DEFAULT_MODEL)
        start = time.perf_counter()
        error_text: str | None = None
        output: dict[str, Any] = {}
        try:
            output = runner_fn(case, [cb], repo_root)
        except Exception as exc:
            error_text = f"{type(exc).__name__}: {exc}"
        latency = time.perf_counter() - start

        det = compute_deterministic_metrics(
            case,
            output,
            latency_seconds=latency,
            token_usage=cb.usage,
            fallback_model=DEFAULT_MODEL,
        )

        entailment = None
        quality = None
        quality_total = None
        report = str(output.get("final_recommendation") or output.get("final_answer") or "")

        should_judge = (
            not skip_llm_judge
            and judge_llm is not None
            and not case.expect_interrupt
            and bool(report.strip())
            and not error_text
        )
        if should_judge:
            try:
                entailment = evaluate_claim_entailment(
                    report,
                    output.get("research_sources") or [],
                    judge_llm=judge_llm,
                    client_doc_excerpts=output.get("client_doc_excerpts") or [],
                )
                quality = evaluate_report_quality(case, report, judge_llm=judge_llm)
                quality_total = quality.total_score
            except Exception as exc:
                error_text = f"JudgeError({type(exc).__name__}): {exc}"

        results.append(
            CaseEvalResult(
                case_id=case.id,
                archetype=case.archetype,
                variant=variant,
                deterministic=det,
                entailment=entailment,
                quality=quality,
                quality_total=quality_total,
                verification_report=output.get("verification_report"),
                report_preview=report,
                sources_used=[
                    {
                        "title": s.get("title", ""),
                        "url": s.get("url", ""),
                        "summary": s.get("summary", ""),
                        "has_excerpt": bool(s.get("content_excerpt")),
                    }
                    for s in (output.get("research_sources") or [])
                    if isinstance(s, dict)
                ],
                error=error_text,
            )
        )

    summary = aggregate_variant_results(variant, results)
    return results, summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run AgentBridge FACT/RACE evaluation harness.")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["v2-fast"],
        choices=list(SUPPORTED_VARIANTS),
        help="One or more variants to benchmark.",
    )
    parser.add_argument(
        "--dataset",
        default=str(get_project_root() / "evals" / "dataset.json"),
        help="Path to the golden evaluation dataset JSON.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on number of cases to run.")
    parser.add_argument(
        "--stratified",
        action="store_true",
        help="When --limit is set, pick cases evenly across all archetypes instead of taking the first N.",
    )
    parser.add_argument(
        "--archetype",
        default=None,
        help="Optional filter to run only a single archetype (e.g. rag_with_client_docs).",
    )
    parser.add_argument(
        "--output-dir",
        default=str(get_project_root() / "evals" / "results"),
        help="Directory to write JSON and Markdown benchmark reports.",
    )
    parser.add_argument(
        "--judge-model",
        default=DEFAULT_MODEL,
        help="Model used for FACT entailment & RACE quality judging.",
    )
    parser.add_argument(
        "--skip-llm-judge",
        action="store_true",
        help="Run deterministic metrics only (no LLM-as-judge calls).",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    load_project_dotenv()
    settings = get_settings()
    if not settings.openai_api_key:
        parser.error("OPENAI_API_KEY is required to run live evaluations.")
    if any(v != "baseline" for v in args.variants) and not settings.serper_api_key:
        parser.error("SERPER_API_KEY is required to benchmark search-enabled variants.")

    cases = load_dataset(args.dataset)
    if args.archetype:
        cases = [c for c in cases if c.archetype == args.archetype]
    if args.limit is not None:
        cap = max(1, args.limit)
        if args.stratified:
            buckets: dict[str, list[EvalCase]] = {}
            for case in cases:
                buckets.setdefault(case.archetype, []).append(case)
            selected: list[EvalCase] = []
            while len(selected) < cap and any(buckets.values()):
                for arch in list(buckets):
                    if buckets[arch] and len(selected) < cap:
                        selected.append(buckets[arch].pop(0))
            cases = selected
        else:
            cases = cases[:cap]

    judge_llm = None if args.skip_llm_judge else build_llm(model=args.judge_model)
    all_summaries: list[VariantSummary] = []
    all_results: dict[str, list[dict[str, Any]]] = {}

    for variant in args.variants:
        print(f"Running variant={variant} on {len(cases)} cases...")
        variant_results, summary = evaluate_variant(
            variant,
            cases,
            judge_llm=judge_llm,
            skip_llm_judge=args.skip_llm_judge,
        )
        all_summaries.append(summary)
        all_results[variant] = [r.model_dump() for r in variant_results]

    markdown = render_markdown_summary(all_summaries)
    print("\n" + markdown + "\n")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    json_path = output_dir / f"benchmark_{stamp}.json"
    md_path = output_dir / f"benchmark_{stamp}.md"

    payload = {
        "timestamp_utc": stamp,
        "dataset": str(args.dataset),
        "case_count": len(cases),
        "judge_model": None if args.skip_llm_judge else args.judge_model,
        "summaries": [s.model_dump() for s in all_summaries],
        "results": all_results,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_path.write_text(f"# AgentBridge Benchmark ({stamp})\n\n{markdown}\n", encoding="utf-8")
    print(f"Saved results to {json_path} and {md_path}")


if __name__ == "__main__":
    main()
