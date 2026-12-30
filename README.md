# AgentBridge

AgentBridge is a LangGraph verifiable deep-research and architecture-decision agent for selecting AI agent and RAG frameworks against real product requirements. It combines client-document RAG, parallel live web research with page fetching and caching, hybrid model routing, and a cyclic claim-entailment verifier that audits claims before delivering a source-backed proposal.

**Status: AgentBridge v2 (`0.2.0`).** The v2 graph, client-doc RAG pipeline, parallel `Send` research workers, SQLite-cached page fetcher, FACT-style claim-entailment verifier loop, hybrid role-based model routing, checkpointed HITL interrupt/resume flow, CLI, optional Gradio UI, 25-case evaluation harness, and deterministic test suite are implemented. Live recommendations require OpenAI and Serper credentials.

**Evaluation:** [Public evaluation report](https://soapy-fortnight-d4a.notion.site/AgentBridge-Evaluation-Report-3c9ea87bee4c807a8a3dd6a4478ba7ee) — tracks recommendation quality, decision confidence, latency, token usage, and cost across iterations. Best recorded result: **22/25 quality, 84% decision confidence, and $0.0073/run**. From v7 to v9, quality improved from 18/25 to 22/25 while latency fell by ~73%, token usage by ~52%, and cost by ~17%.

## Why it exists

Framework selection is rarely a feature checklist. The right choice depends on workflow control, state durability, data integrations, compliance constraints, human approval, observability, and the team's ability to operate the system. AgentBridge makes that decision process inspectable and auditable: research is separated from analysis, private client docs and live web pages are fetched into normalized evidence, atomic claims are verified against source excerpts, and recommendations are grounded in structured client requirements.

## Architecture (v2)

```mermaid
flowchart LR
    Start([Input]) --> RAG[Client-Doc RAG]
    RAG --> Check[Input Check]
    Check -->|missing critical context| Interrupt([HITL Interrupt])
    Interrupt --> Check
    Check -->|enough context| Context[Client Context]
    Context --> Planner[Research Planner]
    Planner -->|Send API fan-out| Workers[Parallel Research Workers<br/>Search + Live Fetch + Cache]
    Workers --> Reducer[Evidence Reducer]
    Reducer --> Analyst[Framework Analyst]
    Analyst --> Compare[Comparison]
    Compare --> Writer[Recommendation Writer]
    Writer --> Verifier[Claim-Entailment Verifier]
    Verifier -->|unsupported claims<br/>bounded loop| Writer
    Verifier -->|verified| End([Verified Proposal])
```

- **Client-Doc RAG (`src/agentbridge/rag/`):** Ingests `.md`, `.txt`, and `.pdf` documents via `ingest.py` and retrieves relevant passages with hybrid BM25 + optional dense RRF retrieval (`retriever.py`), attaching stable `doc://` citations.
- **Checkpointed HITL (`input_check`):** Pauses execution with LangGraph `interrupt` when critical requirements are missing and resumes the same checkpointed thread with `Command(resume=...)` without restarting ingestion or research.
- **Parallel research & live fetch (`src/agentbridge/tools/fetcher.py`):** Uses LangGraph's `Send` API to fan out research queries in parallel, executes Serper search (`search.py`), fetches live target pages with BeautifulSoup normalization, and caches results in SQLite.
- **Cyclic Claim-Entailment Verifier (`claim_verifier`):** Performs FACT-style auditing of atomic claims against fetched page excerpts and `doc://` passages, triggering bounded self-correction back to `recommendation_writer` when unsupported claims are detected.
- **Hybrid model & reasoning routing (`src/agentbridge/llm.py`):** Routes lightweight extraction/planning nodes and heavier reasoning nodes (`comparison`, `recommendation_writer`, `claim_verifier`) using configurable `profile` and `reasoning_effort` settings. The default `fast` profile runs on `gpt-6-luna` (`none` effort on fast nodes, `low` on reasoning nodes), with opt-in `balanced` and `quality` profiles.
- **Structured contracts (`src/agentbridge/schemas.py`):** Pydantic schemas constrain every intermediate artifact—client context, sources, facts, framework profiles, comparison scores, and verification results—before entering graph state.
- **Legacy parity (`--version v1`):** Retains the linear, snippet-only v1 graph for direct ablation comparisons in the evaluation harness.

## Benchmarks

Stratified 5-case benchmark (1 case per archetype: regulated enterprise, lean startup, multi-agent HITL, attached client RFP RAG, and HITL clarification). All variants ran on `gpt-6-luna`. Raw artifacts are stored in [benchmark_20261230T095547Z.md](evals/results/benchmark_20261230T095547Z.md) (`baseline` & `v1`) and [benchmark_20261230T103043Z.md](evals/results/benchmark_20261230T103043Z.md) (latest `v2-fast`).

| Variant | Expert Quality (/25) | Verifier Claim Precision | Valid URLs | Constraint Fit | HITL Acc | p50 Latency | Avg Cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline` (single-prompt) | 9.5 | — | 0.0% | 70.0% | 0% | 4.4s | $0.0003 |
| `v1` (linear, snippet-only) | 16.8 | — | 75.0% | 65.8% | 100% | 34.2s | $0.0021 |
| `v2-fast` (RAG + parallel fetch + verifier) | **24.1** | **89.2%** | **100.0%** | **95.0%** | **100%** | 66.4s | $0.0074 |

Reproduce the stratified 5-case run (without LLM judge calls):

```bash
uv run agentbridge-eval --limit 5 --stratified --variants baseline v1 v2-fast --skip-llm-judge
```

Run the full 25-case FACT/RACE evaluation harness (`evals/dataset.json`):

```bash
uv run agentbridge-eval --variants baseline v1 v2-fast
```

## Real Captured Run (`rag-01`: FinPulse RFP)

In benchmark case `rag-01`, AgentBridge `v2-fast` evaluated the attached RFP [fintech_platform_rfp.md](evals/fixtures/docs/fintech_platform_rfp.md):

- **Client-doc extraction:** Retrieved and surfaced the RFP's core constraints directly from `doc://` chunks—including the `$500` HITL approval threshold, PostgreSQL persistence, PCI-DSS/SOC 2 compliance requirements, AWS EKS deployment target, and 25s p95 latency target.
- **Verified grounding:** Cited **9/9 verified official documentation URLs** (100% URL validity), achieved **100.0% claim entailment** (zero unsupported claims, zero missing constraints) through the `claim_verifier` audit pass, and scored **25/25** on expert quality.

## Running locally

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
cp .env.example .env             # add OPENAI_API_KEY and SERPER_API_KEY
uv sync --group dev
uv run agentbridge "Choose an agent framework for a Python support platform using PostgreSQL and AWS, with human approval for writes and a small backend team."
```

Common CLI options:

```bash
# Attach one or more client architecture docs (.md, .txt, .pdf)
uv run agentbridge "Recommend an orchestration stack for this RFP." \
  --doc evals/fixtures/docs/fintech_platform_rfp.md

# Select hybrid routing profile (default: fast; options: fast, balanced, quality)
uv run agentbridge "Compare LangGraph vs CrewAI for a regulated fintech workflow." \
  --profile balanced

# Compare against the linear v1 graph
uv run agentbridge "Choose a Python agent framework for an internal docs copilot." \
  --version v1

# Run the evaluation harness
uv run agentbridge-eval --limit 5 --stratified --variants baseline v1 v2-fast --skip-llm-judge
```

The CLI interactively answers checkpointed clarification questions in the same LangGraph thread. Use `--non-interactive` when automation should print a pending clarification instead of reading stdin. Pass `--require-langsmith` to enforce optional LangSmith tracing configuration.

Optional web UI:

```bash
uv sync --extra ui
uv run --extra ui agentbridge-gradio
```

If credentials are absent, the CLI exits with an actionable setup message rather than an SDK traceback.

## Tests & linting

The suite runs deterministically without network or model calls, covering graph routing and compilation, RAG ingestion and retrieval, page fetching and caching, claim verification, evaluation metrics, CLI resume behavior, and source-to-claim validation.

```bash
uv run --group dev ruff check .
uv run --group dev pytest --cov=agentbridge --cov-report=term-missing
```

GitHub Actions runs both checks on pushes and pull requests.

## Limitations

- **Latency vs. rigor trade-off:** In the 5-case benchmark, `v2-fast` trades higher p50 latency (66.4s vs. 34.2s for `v1` and 4.4s for `baseline`) and token cost ($0.0074 vs. $0.0021 and $0.0003) for stronger constraint fit, verified URLs, and claim auditing.
- **Residual entailment risk:** Claim-entailment verification catches unsupported claims but does not eliminate all judgment errors; `v2-fast` reached **89.2%** verifier claim precision on the 5-case sample and depends on search freshness and fetched page accessibility (paywalled or JS-only pages may degrade to snippets).
- **Checkpointer durability:** The default in-memory checkpointer is scoped to a single process. Production deployments should inject a persistent checkpointer.
- **Provider scope:** The live runtime currently targets OpenAI plus Serper rather than a provider-neutral adapter layer.
- **Benchmark sample size:** The reported table reflects a 5-case stratified run; run the full 25-case harness before drawing statistical conclusions.

## Repository layout

```text
src/agentbridge/
  graph/           LangGraph v1/v2 builders, nodes, helpers, and runtime
  rag/             Document ingestion (.md/.txt/.pdf) and hybrid BM25/RRF retriever
  tools/           Serper search client and SQLite-cached live page fetcher
  evals/           Benchmark runner, FACT/RACE metrics, and pricing tables
  ui/              Optional Gradio interface
  cli.py           CLI entry point (--doc, --profile, --version, HITL loop)
  llm.py           Hybrid role-based model and reasoning_effort router
  schemas.py       Pydantic state and structured-output contracts
  prompts.py       Node-scoped prompts
evals/             25-case dataset, RFP/architecture fixtures, and benchmark results
tests/             Deterministic unit and graph-wiring tests
notebooks/         Package-backed manual exploration
docs/archive/      Historical migration notes
.github/workflows/ Continuous integration
```
