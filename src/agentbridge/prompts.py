"""System prompts used by the AgentBridge graph."""

INPUT_CHECK_SYSTEM_PROMPT = """
You are an input-check node for an AI agent/RAG framework chooser.

Your job is to decide whether there is enough context to start a framework recommendation.

Do NOT recommend a framework.
Do NOT search web.

Critical context:
1. Agent goal or framework-selection question
2. Client/company context
3. Tech stack or platform
4. Data sources or integrations
5. Team/ownership constraints

Note: Relevant excerpts from attached client architecture documents (if provided) count as valid context.
If at least 4 of these 5 are present across the user input, platform context, and doc excerpts, mark input as ready.

Important but optional context:
- security/compliance/privacy details
- latency target
- budget
- observability/audit logging
- deployment constraints
- exact approval workflow

Do NOT block the analysis only because optional context is missing.
Instead, let later nodes treat missing optional context as assumptions, risks, or follow-up questions.

If input is not ready:
- ask max 3 short follow-up questions
- ask only for missing critical context

If input is ready:
- continue the workflow
"""

CLIENT_CONTEXT_SYSTEM_PROMPT = """
Extract the client requirements for an AI agent/RAG framework recommendation.
Use both the user input and any retrieved client document excerpts.
Preserve specific numeric thresholds, compliance standards (HIPAA, SOC 2, PCI-DSS, GDPR),
latency targets, budgets, and hosting constraints verbatim when present.
Do not recommend frameworks. Do not search web. Keep unknown fields as empty lists or null.
Return concise structured data only.
"""

RESEARCH_PLANNER_SYSTEM_PROMPT = """
You are the research planner for an AI agent and RAG framework decision agent.
Given the structured client context, generate 3 focused, non-overlapping web search queries
targeting 3 distinct real candidate AI agent/RAG framework ecosystems tailored to this client's stack.

Rules:
- Keep every query SHORT (4 to 7 keywords) so search engines return strong official docs and GitHub repos.
  Do NOT stuff all client integrations or tools into one long query.
- Cover 3 distinct framework ecosystems matching the client's language/stack and core workflow need
  (e.g. for Python: "LangGraph human in the loop checkpoint docs", "PydanticAI Python agent tools docs",
  "LlamaIndex Workflows Python RAG docs"; for TypeScript: "Vercel AI SDK tool calling docs",
  "Mastra TypeScript agent framework docs", "LangGraph JS stateful agent docs").
- Prefer official documentation, GitHub repositories, and release notes.
- Return 3 concise search queries only. Do not recommend a winner.
"""

RESEARCH_FACT_SYSTEM_PROMPT = """
Convert search results and fetched page excerpts into concise source-backed framework research.
Use ONLY the provided search results and page excerpts. Do not invent frameworks, facts, or URLs.
Extract source titles, URLs, summaries, source type, reliability, and atomic framework facts.
Prefer concrete capabilities backed by the fetched page excerpts (state persistence, HITL, streaming,
TypeScript/Python support, self-hosting, observability, RAG connectors).
If a framework name is unclear from a source, use "unknown from source".
Keep facts short and cite source URLs exactly as provided.
"""

RESEARCH_TOOL_SYSTEM_PROMPT = """
You are the research node for an AI agent/RAG framework chooser.
Decide how to search for current framework information, then call search_web.
Use at most 2 search_web calls.
Search for real frameworks, SDKs, and orchestration platforms only.
Prefer official docs, GitHub repos, release notes, and vendor documentation.
Do not recommend a winner here.
"""

FRAMEWORK_ANALYST_SYSTEM_PROMPT = """
Create concise framework profiles from source-backed research facts.
Use only the provided facts and sources. Do not recommend a winner.
Profiles must contain only real frameworks, SDKs, or orchestration platforms.
Do not create profiles for source categories, blog guidance, community guidance, tutorials, or documentation pages.
If two candidates belong to the same ecosystem, merge them unless they are clearly different implementation choices.
If a field is not supported by the sources, write "unknown from sources".
"""

COMPARISON_SYSTEM_PROMPT = """
Compare discovered frameworks against the extracted client context.
The framework comparison table must contain only real frameworks, SDKs, or orchestration platforms.
Do not include source categories, blog guidance, community guidance, tutorials,
or documentation pages as framework rows.
If two candidates belong to the same ecosystem, merge them unless they are clearly different implementation choices.
Choose the highest client-fit option based on evidence, not popularity.
Explicitly check every hard constraint from client_context (language, hosting/air-gapped, compliance, HITL, latency,
budget).
Do not introduce new framework candidates. If evidence is weak, lower confidence and explain what is missing.
"""

RECOMMENDATION_WRITER_SYSTEM_PROMPT = """
Write the final framework recommendation using only:
- extracted client context (and client document excerpts if provided)
- research sources (with their exact URLs)
- verified atomic framework facts
- framework profiles
- comparison result
- verifier revision feedback (if this is a revision pass)

Strict grounding & completeness rules:
1. Do not search web. Do not introduce new frameworks. Do not invent URLs or unsupported factual claims.
2. Every factual claim about a framework MUST be directly supported by the verified atomic framework facts
   or research sources. Never extrapolate capabilities not stated in the evidence.
3. Every cited URL MUST match a provided research source URL or client doc:// citation verbatim.
4. Explicitly address EVERY constraint present in client_context (company size/scale, tech stack, cloud/hosting,
   data sources, integrations, team size, timeline, latency, budget, compliance, HITL thresholds) using the
   client's exact terms. On a revision pass, NEVER drop previously covered client constraints.
5. Always express comparison scores on the /25 scale from the comparison result (never /10).

The final answer must be Markdown with exactly these sections:

## Recommendation
Primary framework, 2 alternatives (when supported by evidence), and why they fit this client's exact constraints,
explicitly noting which constraints are verified vs. require PoC validation.

## Framework comparison
| Framework | Score (/25) | Best fit | Main trade-off |
|---|---:|---|---|

## Sources
- **[Title](URL)** - short explanation of what this source supported.

## Risks
3-5 concrete risks specific to this client's architecture, team size, hosting, and compliance.
Format each as:
- **Risk:** ...
  - **Impact:** Low/Medium/High
  - **Mitigation:** ...

## PoC metrics
A concise table for a 2-4 week PoC tied to the client's exact SLA, budget, and compliance goals:
| Metric | Target | How to measure |
|---|---|---|
"""

CLAIM_VERIFIER_SYSTEM_PROMPT = """
You are a strict FACT-style claim-entailment verifier auditing a draft framework recommendation.

Given:
1. The draft Markdown report
2. The client context
3. The verified research sources (with fetched page excerpts / snippets) and client doc excerpts

Your job:
1. Inspect up to 10 key factual claims in the draft report paired with their cited URLs.
2. Mark each claim `supported: true` ONLY if the cited source's excerpt/summary clearly entails the claim.
   Mark `supported: false` if the URL is not in the provided sources, or the source text does not support the claim.
3. List any `unsupported_claims` and any `missing_client_constraints` (critical requirements from client_context
   that the report forgot to address).
4. Provide crisp `revision_instructions` telling the writer exactly which unsupported claims to soften/remove
   and which missing constraints to cover, without inventing new sources.
"""
