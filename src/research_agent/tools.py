"""Tools the agent can use: web search and page reading. Both are free, no API key."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import httpx


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str


class Tools(Protocol):
    def search(self, query: str, max_results: int) -> list[SearchResult]: ...
    def read(self, url: str, max_chars: int) -> str: ...


class WebTools:
    """Real tools: DuckDuckGo search (via the `ddgs` package) + httpx + trafilatura."""

    def __init__(self, timeout: float = 15.0):
        self.timeout = timeout

    def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        from ddgs import DDGS

        try:
            hits = DDGS().text(query, max_results=max_results) or []
        except Exception:  # noqa: BLE001
            # Search providers rate-limit sometimes; the agent continues with what it has.
            return []
        return [
            SearchResult(title=h.get("title", ""), url=h.get("href", ""), snippet=h.get("body", ""))
            for h in hits
            if h.get("href")
        ]

    def read(self, url: str, max_chars: int = 6000) -> str:
        import trafilatura

        try:
            resp = httpx.get(
                url,
                timeout=self.timeout,
                follow_redirects=True,
                headers={"User-Agent": "Mozilla/5.0 (research-agent portfolio project)"},
            )
            resp.raise_for_status()
        except httpx.HTTPError:
            return ""
        text = trafilatura.extract(resp.text, include_comments=False, include_tables=False) or ""
        return text[:max_chars]
