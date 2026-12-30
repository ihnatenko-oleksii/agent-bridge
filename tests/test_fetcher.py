from pathlib import Path

from agentbridge.tools.fetcher import PageCache, enrich_sources_with_excerpts, extract_clean_text, fetch_url_excerpt


class FakeResponse:
    def __init__(self, status_code: int, text: str, content_type: str = "text/html"):
        self.status_code = status_code
        self.text = text
        self.headers = {"content-type": content_type}


class FakeHTTPClient:
    def __init__(self, responses: dict[str, FakeResponse]):
        self.responses = responses
        self.calls: list[str] = []

    def get(self, url: str, **kwargs):
        self.calls.append(url)
        return self.responses[url]


def test_extract_clean_text_strips_boilerplate():
    html = """
    <html>
      <head><style>.x{}</style><script>alert(1)</script></head>
      <body>
        <nav>Menu links</nav>
        <main><h1>LangGraph</h1><p>Durable stateful agent workflows with HITL checkpoints.</p></main>
        <footer>Copyright 2026</footer>
      </body>
    </html>
    """
    cleaned = extract_clean_text(html)
    assert "LangGraph" in cleaned
    assert "Durable stateful agent workflows" in cleaned
    assert "Menu links" not in cleaned
    assert "alert(1)" not in cleaned


def test_fetch_url_excerpt_uses_sqlite_cache(tmp_path: Path):
    cache = PageCache(tmp_path / "cache.sqlite")
    client = FakeHTTPClient(
        {
            "https://docs.example.com/guide": FakeResponse(
                200, "<html><body><main><p>Official guide excerpt for checkpoints.</p></main></body></html>"
            )
        }
    )

    first = fetch_url_excerpt("https://docs.example.com/guide?utm_source=test", cache=cache, http_client=client)
    second = fetch_url_excerpt("https://docs.example.com/guide", cache=cache, http_client=client)

    assert first == second
    assert "Official guide excerpt" in (first or "")
    assert len(client.calls) == 1


def test_enrich_sources_prioritizes_official_docs_and_caps_fetches():
    sources = [
        {"title": "Blog", "url": "https://medium.com/post", "source_type": "technical_blog", "summary": "blog"},
        {"title": "Docs", "url": "https://docs.example.com/a", "source_type": "official_docs", "summary": "docs"},
        {"title": "Repo", "url": "https://github.com/org/repo", "source_type": "github", "summary": "repo"},
    ]
    fetched: list[str] = []

    def fake_fetcher(url: str) -> str | None:
        fetched.append(url)
        return f"EXCERPT:{url}"

    enriched = enrich_sources_with_excerpts(sources, max_fetch=2, fetcher=fake_fetcher)

    assert set(fetched) == {"https://docs.example.com/a", "https://github.com/org/repo"}
    assert enriched[1]["content_excerpt"] == "EXCERPT:https://docs.example.com/a"
    assert enriched[2]["content_excerpt"] == "EXCERPT:https://github.com/org/repo"
    assert "content_excerpt" not in enriched[0]
