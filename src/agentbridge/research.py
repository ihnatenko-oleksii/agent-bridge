"""Deterministic validation for model-produced research evidence."""

from __future__ import annotations

from typing import Any

from agentbridge.graph.helpers import dedupe_sources
from agentbridge.schemas import FrameworkResearchResult
from agentbridge.source_urls import normalize_source_url


def validate_research_evidence(
    result: FrameworkResearchResult,
    *,
    excerpt_by_url: dict[str, str] | None = None,
) -> dict[str, list[dict[str, Any]] | list[str]]:
    """Keep only facts that cite one of the normalized, non-empty source URLs."""
    excerpt_by_url = excerpt_by_url or {}
    normalized_sources = []
    for source in result.sources:
        url = normalize_source_url(source.url)
        if not url:
            continue
        source_record = source.model_dump()
        source_record["url"] = url
        if not source_record.get("content_excerpt") and url in excerpt_by_url:
            source_record["content_excerpt"] = excerpt_by_url[url]
        normalized_sources.append(source_record)

    sources = dedupe_sources(normalized_sources)
    known_urls = {source["url"] for source in sources}
    facts = []
    for fact in result.raw_framework_facts:
        source_url = normalize_source_url(fact.source_url)
        if source_url not in known_urls:
            continue
        fact_record = fact.model_dump()
        fact_record["source_url"] = source_url
        facts.append(fact_record)

    return {
        "research_queries": result.research_queries,
        "research_sources": sources,
        "raw_framework_facts": facts,
    }


def merge_worker_evidence(
    worker_sources: list[dict[str, Any]],
    worker_facts: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Deduplicate sources and filter facts merged from parallel research workers."""
    normalized_sources: list[dict[str, Any]] = []
    for src in worker_sources:
        url = normalize_source_url(src.get("url"))
        if not url:
            continue
        rec = dict(src)
        rec["url"] = url
        normalized_sources.append(rec)

    sources = dedupe_sources(normalized_sources)
    known_urls = {src["url"] for src in sources}

    seen_facts: set[tuple[str, str, str]] = set()
    facts: list[dict[str, Any]] = []
    for fact in worker_facts:
        source_url = normalize_source_url(fact.get("source_url"))
        if not source_url or source_url not in known_urls:
            continue
        key = (str(fact.get("framework", "")).lower(), str(fact.get("fact", "")).strip().lower(), source_url)
        if key in seen_facts:
            continue
        seen_facts.add(key)
        rec = dict(fact)
        rec["source_url"] = source_url
        facts.append(rec)

    return {
        "research_sources": sources,
        "raw_framework_facts": facts,
    }
