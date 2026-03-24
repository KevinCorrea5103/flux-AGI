"""Executor — carries out individual plan steps using tools and reasoning.

The executor is the 'motor cortex' of Flux: it translates abstract plan
steps into concrete tool calls and actions.
"""

from __future__ import annotations

from typing import Any

from flux.llm.client import FluxLLM
from flux.memory.working import WorkingMemory


EXECUTOR_SYSTEM = """You are the execution module of Flux, an AGI system.
Your job is to execute a single plan step by choosing the right tool and arguments.

You must respond with a JSON object:
{
    "reasoning": "brief explanation of your approach",
    "tool": "tool_name",
    "args": { ... tool arguments ... },
    "fallback": "what to try if this fails"
}

If the step requires pure reasoning (no tool), use tool: "think" with args: {"thought": "..."}.
If the step is already satisfied by context, use tool: "noop" with args: {"reason": "..."}.
"""


class Executor:
    """Executes individual plan steps by selecting and calling tools."""

    def __init__(self, llm: FluxLLM, tool_registry: Any = None):
        self.llm = llm
        self.tool_registry = tool_registry

    def execute_step(
        self,
        step: str,
        working_memory: WorkingMemory,
    ) -> dict[str, Any]:
        """Execute a single plan step. Returns the result."""
        context = working_memory.to_context_string()
        available_tools = []
        if self.tool_registry:
            available_tools = self.tool_registry.list_tools()

        tools_desc = ""
        if available_tools:
            tools_desc = "\n## Available Tools\n"
            for tool_info in available_tools:
                tools_desc += f"- **{tool_info['name']}**: {tool_info['description']}\n"
                if tool_info.get("parameters"):
                    tools_desc += f"  Parameters: {tool_info['parameters']}\n"

        prompt = (
            f"Execute this step:\n\n"
            f"## Step\n{step}\n"
            f"\n## Working Memory\n{context}\n"
            f"{tools_desc}\n"
            f"Decide which tool to use and with what arguments."
        )

        try:
            decision = self.llm.extract_json(prompt, system=EXECUTOR_SYSTEM)
        except Exception as e:
            return {
                "success": False,
                "error": f"Failed to decide action: {e}",
                "tool": "error",
            }

        tool_name = decision.get("tool", "think")
        tool_args = decision.get("args", {})
        reasoning = decision.get("reasoning", "")

        # Execute the chosen tool
        if tool_name == "think":
            return {
                "success": True,
                "tool": "think",
                "result": tool_args.get("thought", reasoning),
            }

        if tool_name == "noop":
            return {
                "success": True,
                "tool": "noop",
                "result": tool_args.get("reason", "Step already satisfied"),
            }

        # Call the actual tool
        if self.tool_registry:
            try:
                result = self.tool_registry.call(tool_name, **tool_args)
                return {
                    "success": True,
                    "tool": tool_name,
                    "result": result,
                    "reasoning": reasoning,
                }
            except Exception as e:
                # Try fallback
                fallback = decision.get("fallback", "")
                return {
                    "success": False,
                    "tool": tool_name,
                    "error": str(e),
                    "fallback": fallback,
                    "reasoning": reasoning,
                }

        return {
            "success": False,
            "tool": tool_name,
            "error": f"Tool '{tool_name}' not found in registry",
        }
