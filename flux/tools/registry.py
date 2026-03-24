"""Tool Registry — manages all tools available to Flux.

Tools are the agent's interface with the external world.
Each tool has a name, description, parameter schema, and callable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Tool:
    """A registered tool that Flux can use."""
    name: str
    description: str
    parameters: dict[str, str]  # param_name → description
    fn: Callable[..., Any]
    category: str = "general"


class ToolRegistry:
    """Central registry for all tools available to the agent."""

    def __init__(self):
        self._tools: dict[str, Tool] = {}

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
