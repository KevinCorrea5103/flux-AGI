"""Executor — ACTUALLY calls tools. No fake XML. No narration. Real execution."""

from __future__ import annotations

import json
import re
import traceback
from typing import Any

from flux.llm.client import FluxLLM
from flux.memory.working import WorkingMemory


EXECUTOR_SYSTEM = """You are a tool-calling dispatcher. Given a task step, return ONLY a JSON object selecting which tool to call.

RULES:
1. Return ONLY valid JSON. No markdown. No XML. No explanation.
2. Format: {"tool": "name", "args": {"key": "value"}}
3. For multiple tools: [{"tool": "name1", "args": {...}}, {"tool": "name2", "args": {...}}]
4. Use REAL values — actual file paths, real code, real URLs. Never placeholders.
5. If writing code/HTML, put the FULL content in the args, not a summary.
6. "think" tool for pure reasoning: {"tool": "think", "args": {"thought": "..."}}
7. ESCAPE all quotes in string values with backslash: \" for quotes inside strings
8. For multiline content, use \\n for newlines

IMPORTANT: You are writing ACTUAL arguments that will be passed to REAL functions.
The file_write tool ACTUALLY writes files. The open_file tool ACTUALLY opens them.
The code_execute tool ACTUALLY runs Python code. Use real, complete values."""


class Executor:
    """Executes plan steps by calling REAL tools. Shows progress."""

    def __init__(self, llm: FluxLLM, tool_registry: Any = None):
        self.llm = llm
        self.tool_registry = tool_registry
        self.on_action: Any = None  # callback for live progress

    def _notify(self, message: str) -> None:
        """Notify the CLI of what we're doing."""
        if self.on_action:
            self.on_action(message)

    def _sanitize_json_string(self, raw_response: str) -> str:
        """Attempt to fix common JSON formatting issues."""
        # Remove any markdown code blocks
        raw_response = re.sub(r'^```(?:json)?\s*', '', raw_response, flags=re.MULTILINE)
        raw_response = re.sub(r'\s*```$', '', raw_response, flags=re.MULTILINE)
        
        # Fix unescaped quotes inside strings
        # This is a heuristic approach - find patterns like "key": "value with "quotes" inside"
        def fix_quotes(match):
            key = match.group(1)
            value = match.group(2)
            # Escape any unescaped quotes inside the value
            fixed_value = value.replace('\\"', '\x00')  # Temporarily replace already escaped quotes
            fixed_value = fixed_value.replace('"', '\\"')  # Escape unescaped quotes
            fixed_value = fixed_value.replace('\x00', '\\"')  # Restore already escaped quotes
            return f'"{key}": "{fixed_value}"'
        
        # Pattern to match JSON string values
        raw_response = re.sub(r'"([^"]+)"\s*:\s*"([^"]*(?:"[^"]*)*?)"(?=\s*[,}])', fix_quotes, raw_response)
        
        return raw_response.strip()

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

        prompt = f"""Execute this step by calling the appropriate tool(s):

Step: {step}

Available tools:
{tools_desc}

Remember: Return ONLY valid JSON. Escape quotes properly."""

        self._notify(f"🔧 Executing: {step}")
        
        try:
            llm_response = self.llm.think(prompt, system=EXECUTOR_SYSTEM, temperature=0.2)
            response = llm_response.content
            
            # Sanitize the response
            sanitized = self._sanitize_json_string(response)
            
            # Try to parse the JSON
            try:
                tool_calls = json.loads(sanitized)
            except json.JSONDecodeError as e:
                # If parsing fails, try to extract just the tool call part
                match = re.search(r'\{[^{}]*"tool"[^{}]*\}', sanitized, re.DOTALL)
                if match:
                    tool_calls = json.loads(match.group())
                else:
                    # Last resort: create a think action with the error
                    tool_calls = {
                        "tool": "think",
                        "args": {"thought": f"JSON parsing failed: {str(e)}. Original step: {step}"}
                    }
            
            # Ensure it's a list
            if isinstance(tool_calls, dict):
                tool_calls = [tool_calls]
            
            # Execute each tool call
            all_results = []
            last_tool = "think"
            last_result = ""
            for call in tool_calls:
                tool_name = call.get("tool", "think")
                args = call.get("args", {})
                last_tool = tool_name

                if tool_name == "think":
                    thought = args.get("thought", "")
                    self._notify(f"  [think] {thought[:120]}")
                    last_result = thought
                    all_results.append(thought)
                elif self.tool_registry and tool_name:
                    args_preview = ", ".join(f"{k}={repr(v)[:50]}" for k, v in args.items())
                    self._notify(f"  [exec] {tool_name}({args_preview})")
                    try:
                        clean_args = {k: v for k, v in args.items() if v is not None}
                        result = self.tool_registry.call(tool_name, **clean_args)
                        self._notify(f"    -> {str(result)[:150]}")
                        last_result = result
                        all_results.append(str(result))
                    except Exception as tool_err:
                        self._notify(f"    -> ERROR: {tool_err}")
                        return {"success": False, "tool": tool_name, "error": str(tool_err)}
                else:
                    return {"success": False, "tool": tool_name, "error": f"Unknown tool: {tool_name}"}

            combined = "; ".join(str(r)[:200] for r in all_results)
            return {"success": True, "tool": last_tool, "result": combined}

        except Exception as e:
            self._notify(f"  [error] {e}")
            return {"success": False, "tool": "error", "error": str(e)}
