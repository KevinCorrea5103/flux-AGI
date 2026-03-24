"""Web Tools — gives Flux the ability to search and fetch from the internet."""

from __future__ import annotations

import json
from typing import Any
from urllib.parse import quote_plus

import httpx
from bs4 import BeautifulSoup

from flux.tools.registry import Tool


def web_search(query: str, max_results: int = 5) -> str:
    """Search the web using DuckDuckGo HTML (no API key needed)."""
    url = f"https://html.duckduckgo.com/html/?q={quote_plus(query)}"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        )
    }

    try:
        resp = httpx.get(url, headers=headers, timeout=15, follow_redirects=True)
        resp.raise_for_status()
    except Exception as e:
        return f"Search failed: {e}"

    soup = BeautifulSoup(resp.text, "html.parser")
    results = []
    for item in soup.select(".result")[:max_results]:
        title_el = item.select_one(".result__title")
        snippet_el = item.select_one(".result__snippet")
        link_el = item.select_one(".result__url")
        title = title_el.get_text(strip=True) if title_el else "No title"
        snippet = snippet_el.get_text(strip=True) if snippet_el else ""
        link = link_el.get_text(strip=True) if link_el else ""
        results.append(f"**{title}**\n{link}\n{snippet}")

    if not results:
        return "No results found."
    return "\n\n---\n\n".join(results)


def web_fetch(url: str, max_length: int = 5000) -> str:
    """Fetch and extract text content from a URL."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36"
        )
    }

    try:
        resp = httpx.get(url, headers=headers, timeout=20, follow_redirects=True)
        resp.raise_for_status()
    except Exception as e:
        return f"Fetch failed: {e}"

    soup = BeautifulSoup(resp.text, "html.parser")

    # Remove script, style, nav elements
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()

    text = soup.get_text(separator="\n", strip=True)

    # Clean up excessive whitespace
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    text = "\n".join(lines)

    if len(text) > max_length:
        text = text[:max_length] + "\n\n[... truncated]"

    return text


def register_web_tools(registry: Any) -> None:
    """Register web tools with the tool registry."""
    registry.register(Tool(
        name="web_search",
        description="Search the internet using DuckDuckGo. Returns titles, URLs, and snippets.",
        parameters={"query": "Search query string", "max_results": "Max results (default 5)"},
        fn=web_search,
        category="web",
    ))
    registry.register(Tool(
        name="web_fetch",
        description="Fetch and extract text content from a URL.",
        parameters={"url": "URL to fetch", "max_length": "Max chars to return (default 5000)"},
        fn=web_fetch,
        category="web",
    ))
