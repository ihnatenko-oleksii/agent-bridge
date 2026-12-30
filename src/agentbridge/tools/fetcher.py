"""Live web page fetching, clean text extraction, and local SQLite caching."""

from __future__ import annotations

import contextlib
import re
import sqlite3
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
from bs4 import BeautifulSoup

from agentbridge.config import get_project_root
from agentbridge.source_urls import normalize_source_url

DEFAULT_CACHE_TTL_SECONDS = 7 * 24 * 3600
USER_AGENT = "AgentBridge/0.2 (+https://github.com/agentbridge; technical-research-agent)"
SOURCE_PRIORITY = {
    "official_docs": 0,
    "github": 1,
    "release_notes": 2,
    "vendor_docs": 3,
    "technical_blog": 4,
    "other": 5,
}


class PageCache:
    """Thread-safe lightweight SQLite cache for fetched documentation excerpts."""

    def __init__(self, db_path: str | Path | None = None, *, ttl_seconds: int = DEFAULT_CACHE_TTL_SECONDS) -> None:
        self.db_path = Path(db_path) if db_path else get_project_root() / ".cache" / "page_cache.sqlite"
        self.ttl_seconds = ttl_seconds
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, timeout=5.0)

    def _init_db(self) -> None:
        with contextlib.closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS pages (
                        url TEXT PRIMARY KEY,
                        content TEXT NOT NULL,
                        fetched_at REAL NOT NULL
                    )
                    """
                )

    def get(self, url: str) -> str | None:
        now = time.time()
        with contextlib.closing(self._connect()) as conn:
            row = conn.execute("SELECT content, fetched_at FROM pages WHERE url = ?", (url,)).fetchone()
        if not row:
            return None
        content, fetched_at = row
        if self.ttl_seconds > 0 and (now - float(fetched_at)) > self.ttl_seconds:
            return None
        return str(content)

    def set(self, url: str, content: str) -> None:
        with contextlib.closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    "INSERT OR REPLACE INTO pages (url, content, fetched_at) VALUES (?, ?, ?)",
                    (url, content, time.time()),
                )


def extract_clean_text(html: str, *, max_chars: int = 3500) -> str:
    """Extract readable main text from an HTML page, stripping boilerplate tags."""
    if not html:
        return ""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "header", "aside", "form"]):
        tag.decompose()

    main = soup.find("main") or soup.find("article") or soup.body or soup
    raw_text = main.get_text(separator="\n")
    lines = [" ".join(line.split()) for line in raw_text.splitlines()]
    non_empty = [line for line in lines if len(line) > 2]
    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(non_empty)).strip()
    return cleaned[:max_chars]


def fetch_url_excerpt(
    url: str,
    *,
    cache: PageCache | None = None,
    http_client: Any = None,
    timeout: float = 8.0,
    max_chars: int = 3500,
) -> str | None:
    """Fetch and clean a single URL, returning None safely on network/HTTP failures."""
    canonical = normalize_source_url(url)
    if not canonical:
        return None

    if cache is not None:
        cached = cache.get(canonical)
        if cached is not None:
            return cached[:max_chars]

    try:
        if http_client is not None:
            response = http_client.get(canonical, timeout=timeout, follow_redirects=True)
        else:
            with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=timeout, follow_redirects=True) as client:
                response = client.get(canonical)

        status_code = getattr(response, "status_code", 200)
        if status_code >= 400:
            return None

        content_type = str(getattr(response, "headers", {}).get("content-type", "")).lower()
        text = getattr(response, "text", "") or ""
        if "html" in content_type or "<html" in text[:500].lower():
            excerpt = extract_clean_text(text, max_chars=max_chars)
        elif "text/" in content_type or "json" in content_type or "markdown" in content_type or not content_type:
            excerpt = " ".join(text.split())[:max_chars]
        else:
            return None

        if excerpt and cache is not None:
            cache.set(canonical, excerpt)
        return excerpt or None
    except Exception:
        return None


def enrich_sources_with_excerpts(
    sources: list[dict[str, Any]],
    *,
    max_fetch: int = 4,
    cache: PageCache | None = None,
    fetcher: Callable[[str], str | None] | None = None,
    max_workers: int = 4,
) -> list[dict[str, Any]]:
    """Fetch page excerpts in parallel for top-priority sources without mutating inputs."""
    if not sources or max_fetch <= 0:
        return [dict(src) for src in sources]

    enriched = [dict(src) for src in sources]
    indexed = sorted(
        range(len(enriched)),
        key=lambda i: (SOURCE_PRIORITY.get(str(enriched[i].get("source_type", "other")), 5), i),
    )
    to_fetch = [i for i in indexed if not enriched[i].get("content_excerpt")][:max_fetch]
    if not to_fetch:
        return enriched

    fetch_fn = fetcher or (lambda url: fetch_url_excerpt(url, cache=cache))

    with ThreadPoolExecutor(max_workers=min(max_workers, len(to_fetch))) as pool:
        futures = {pool.submit(fetch_fn, str(enriched[i].get("url", ""))): i for i in to_fetch}
        for future, idx in futures.items():
            try:
                excerpt = future.result()
            except Exception:
                excerpt = None
            if excerpt:
                enriched[idx]["content_excerpt"] = excerpt

    return enriched
