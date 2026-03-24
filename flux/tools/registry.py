"""Tool Registry — manages all tools available to Flux.

Tools are the agent's interface with the external world.
Each tool has a name, description, parameter schema, and callable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable
import requests
import json


@dataclass
class Tool:
    """A registered tool that Flux can use."""
    name: str
    description: str
    parameters: dict[str, str]  # param_name → description
    fn: Callable[..., Any]
    category: str = "general"


def web_search(query: str, max_results: int = 5) -> list[dict[str, str]]:
    """Search the web using DuckDuckGo's API.
    
    Args:
        query: The search query string
        max_results: Maximum number of results to return (default: 5)
        
    Returns:
        List of search results, each containing title, link, and snippet
    """
    try:
        # DuckDuckGo instant answer API
        url = "https://api.duckduckgo.com/"
        params = {
            "q": query,
            "format": "json",
            "no_html": "1",
            "skip_disambig": "1"
        }
        
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        results = []
        
        # Check for instant answer
        if data.get("AbstractText"):
            results.append({
                "title": data.get("Heading", ""),
                "link": data.get("AbstractURL", ""),
                "snippet": data.get("AbstractText", "")
            })
        
        # Add related topics
        for topic in data.get("RelatedTopics", [])[:max_results-len(results)]:
            if isinstance(topic, dict) and "Text" in topic:
                results.append({
                    "title": topic.get("Text", "").split(" - ")[0] if " - " in topic.get("Text", "") else topic.get("Text", ""),
                    "link": topic.get("FirstURL", ""),
                    "snippet": topic.get("Text", "")
                })
        
        # If no results yet, try a different approach with DuckDuckGo HTML search
        if not results:
            # Fallback to a simple web scraping approach or return empty
            return [{
                "title": "No results found",
                "link": "",
                "snippet": f"No results found for query: {query}"
            }]
            
        return results[:max_results]
        
    except Exception as e:
        return [{
            "title": "Search Error",
            "link": "",
            "snippet": f"Error performing search: {str(e)}"
        }]


class ToolRegistry:
    """Central registry for all tools available to the agent."""

    def __init__(self):
        self._tools: dict[str, Tool] = {}
        self._register_default_tools()

    def _register_default_tools(self) -> None:
        """Register default built-in tools."""
        # Register web search tool
        web_search_tool = Tool(
            name="web_search",
            description="Search the internet using DuckDuckGo and return relevant results",
            parameters={
                "query": "The search query string",
                "max_results": "Maximum number of results to return (optional, default: 5)"
            },
            fn=web_search,
            category="search"
        )
        self.register(web_search_tool)

    def register(self, tool: Tool) -> None:
        """Register a new tool."""
        self._tools[tool.name] = tool

    def call(self, name: str, **kwargs: Any) -> Any:
        """Call a tool by name with arguments."""
        if name not in self._tools:
            raise ValueError(
                f"Tool '{name}' not found. Available: {list(self._tools.keys())}"
            )
        tool = self._tools[name]
        return tool.fn(**kwargs)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def list_tools(self) -> list[dict[str, Any]]:
        """List all available tools with their descriptions."""
        return [
            {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
                "category": t.category,
            }
            for t in self._tools.values()
        ]

    def list_names(self) -> list[str]:
        return list(self._tools.keys())

    @property
    def count(self) -> int:
        return len(self._tools)