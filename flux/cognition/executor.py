"""Executor — carries out actions by calling REAL tools.

The executor translates LLM decisions into actual tool calls.
It can also execute multiple tools in sequence autonomously.
"""

from __future__ import annotations

from typing import Any

from flux.llm.client import FluxLLM
from flux.memory.working import WorkingMemory


EXECUTOR_SYSTEM = """You are the execution module of Flux.
Your ONLY job is to pick the right tool and arguments to execute a step.

RESPOND ONLY WITH JSON. No other text.

Format:
{"tool": "tool_name", "args": {"param": "value"}}

If multiple tools are needed, return an array:
[{"tool": "tool1", "args": {...}}, {"tool": "tool2", "args": {...}}]

Special tools:
- "think": for pure reasoning, args: {"thought": "..."}
- "noop": if step is already done, args: {"reason": "..."}

ALWAYS prefer a real tool over "think" or "noop".
ALWAYS use actual file paths, URLs, and real values — never placeholders."""


class Executor:
    """Executes plan steps by calling real tools."""

    def __init__(self, llm: FluxLLM, tool_registry: Any = None):
        self.llm = llm
        self.tool_registry = tool_registry

    def execute_step(
        self,
        step: str,
        working_memory: WorkingMemory,
    ) -> dict[str, Any]:
        """Execute a single plan step — calls REAL tools."""
        available_tools = []
        if self.tool_registry:
            available_tools = self.tool_registry.list_tools()

        tools_desc = "\n".join(
            f"- {t['name']}({', '.join(t.get('parameters', {}).keys())}): {t['description']}"
            for t in available_tools
        )

        # Include recent context so LLM knows what files were created, etc.
        recent_context = ""
        for thought in working_memory.get_recent_thoughts(5):
            recent_context += f"- [{thought.action}] → {str(thought.result)[:200]}\n"

        prompt = (
            f"Step to execute: {step}\n\n"
            f"Recent actions:\n{recent_context}\n\n"
            f"Available tools:\n{tools_desc}\n\n"
            f"Pick the tool and args. JSON only."
        )

        try:
            decision = self.llm.extract_json(prompt, system=EXECUTOR_SYSTEM)
        except Exception as e:
            return {"success": False, "error": f"Decision failed: {e}", "tool": "error"}

        # Handle array of actions (sequential execution)
        if isinstance(decision, list):
            return self._execute_sequence(decision)

        return self._execute_single(decision)

    def execute_direct(self, tool_name: str, **kwargs: Any) -> dict[str, Any]:
        """Execute a tool directly without LLM decision — for autonomous actions."""
        if not self.tool_registry:
            return {"success": False, "error": "No tool registry"}
        try:
            result = self.tool_registry.call(tool_name, **kwargs)
            return {"success": True, "tool": tool_name, "result": result}
        except Exception as e:
            return {"success": False, "tool": tool_name, "error": str(e)}

    def _execute_single(self, decision: dict) -> dict[str, Any]:
        tool_name = decision.get("tool", "think")
        tool_args = decision.get("args", {})

        if tool_name == "think":
            return {
                "success": True,
                "tool": "think",
                "result": tool_args.get("thought", ""),
            }
        if tool_name == "noop":
            return {
                "success": True,
                "tool": "noop",
                "result": tool_args.get("reason", "Already done"),
            }

        if self.tool_registry:
            try:
                # Clean args — remove None values
                clean_args = {k: v for k, v in tool_args.items() if v is not None}
                result = self.tool_registry.call(tool_name, **clean_args)
                return {"success": True, "tool": tool_name, "result": result}
            except Exception as e:
                return {"success": False, "tool": tool_name, "error": str(e)}

        return {"success": False, "tool": tool_name, "error": "Tool not found"}

    def _execute_sequence(self, actions: list[dict]) -> dict[str, Any]:
        """Execute a sequence of tool calls."""
        results = []
        for action in actions:
            r = self._execute_single(action)
            results.append(r)
            if not r.get("success"):
                break  # stop on first failure

        all_success = all(r.get("success") for r in results)
        return {
            "success": all_success,
            "tool": "sequence",
            "result": results,
        }
