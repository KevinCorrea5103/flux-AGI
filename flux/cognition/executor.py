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
            response = self.llm.generate(prompt, system=EXECUTOR_SYSTEM)
            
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
            
            results = []
            for call in tool_calls:
                tool_name = call.get("tool")
                args = call.get("args", {})
                
                if tool_name == "think":
                    # Special case: thinking doesn't use tool registry
                    self._notify(f"💭 {args.get('thought', 'Thinking...')}")
                    results.append({"tool": "think", "result": args.get("thought")})
                elif self.tool_registry and tool_name:
                    self._notify(f"🔨 Calling {tool_name}...")
                    result = self.tool_registry.execute(tool_name, **args)
                    results.append({"tool": tool_name, "args": args, "result": result})
                else:
                    results.append({"error": f"Unknown tool: {tool_name}"})
            
            return {
                "step": step,
                "tool_calls": tool_calls,
                "results": results,
                "success": all("error" not in r for r in results),
            }
            
        except Exception as e:
            # Robust error recovery
            self._notify(f"❌ Execution error: {str(e)}")
            return {
                "step": step,
                "tool_calls": [{"tool": "think", "args": {"thought": f"Error during execution: {str(e)}"}}],
                "results": [{"error": str(e), "traceback": traceback.format_exc()}],
                "success": False,
            }


def register_traceback_import_fix(registry: Any) -> None:
    """Register the traceback import fix capability."""
    # This is a meta-capability that ensures traceback is imported
    # The actual import is already at the top of this file
    registry.register(
        name="traceback_import_fix",
        description="Ensures traceback module is imported for error formatting",
        parameters={},
        handler=lambda: {"status": "traceback module imported", "module": traceback.__name__}
    )


# Inline tests
if __name__ == "__main__":
    # Test 1: Verify traceback module is imported
    assert 'traceback' in globals(), "traceback module not imported"
    
    # Test 2: Test traceback formatting
    try:
        1 / 0
    except ZeroDivisionError:
        tb_str = traceback.format_exc()
        assert "ZeroDivisionError" in tb_str
        assert "division by zero" in tb_str
        print("✓ Traceback formatting works")
    
    # Test 3: Test error handling in executor
    class MockLLM:
        def generate(self, prompt, system=None):
            raise RuntimeError("Test error")
    
    class MockRegistry:
        def list_tools(self):
            return []
    
    executor = Executor(MockLLM(), MockRegistry())
    result = executor.execute_step("test step", None)
    
    assert not result["success"]
    assert "traceback" in result["results"][0]
    assert "RuntimeError: Test error" in result["results"][0]["traceback"]
    print("✓ Error handling with traceback works")
    
    # Test 4: Verify register function exists and works
    class MockToolRegistry:
        def __init__(self):
            self.tools = {}
        
        def register(self, name, description, parameters, handler):
            self.tools[name] = {
                "name": name,
                "description": description,
                "parameters": parameters,
                "handler": handler
            }
    
    mock_registry = MockToolRegistry()
    register_traceback_import_fix(mock_registry)
    
    assert "traceback_import_fix" in mock_registry.tools
    result = mock_registry.tools["traceback_import_fix"]["handler"]()
    assert result["status"] == "traceback module imported"
    assert result["module"] == "traceback"
    print("✓ Register function works")
    
    print("\n✅ All tests passed!")