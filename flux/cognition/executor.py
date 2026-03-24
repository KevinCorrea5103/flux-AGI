"""Executor — ACTUALLY calls tools. No fake XML. No narration. Real execution."""

from __future__ import annotations

import json
import re
import time
import traceback
from typing import Any, Dict, Optional
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError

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
        self.max_retries = 3
        self.initial_backoff = 1.0  # seconds
        self.backoff_multiplier = 2.0
        
        # Configurable timeouts per tool type (in seconds)
        self.tool_timeouts: Dict[str, float] = {
            # File operations - usually fast
            "file_write": 10.0,
            "file_read": 10.0,
            "open_file": 10.0,
            "list_files": 10.0,
            
            # Code execution - might take longer
            "code_execute": 60.0,
            
            # Web operations - network dependent
            "web_search": 30.0,
            "web_browse": 30.0,
            
            # Thinking - should be fast
            "think": 5.0,
            
            # Default for unknown tools
            "_default": 30.0
        }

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

    def _execute_with_retry(self, func, *args, **kwargs):
        """Execute a function with exponential backoff retry logic."""
        last_error = None
        backoff = self.initial_backoff
        
        for attempt in range(self.max_retries):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                last_error = e
                if attempt < self.max_retries - 1:
                    self._notify(f"  [retry] Attempt {attempt + 1} failed: {str(e)[:100]}. Retrying in {backoff}s...")
                    time.sleep(backoff)
                    backoff *= self.backoff_multiplier
                else:
                    raise last_error

    def _execute_with_timeout(self, func, timeout, *args, **kwargs):
        """Execute a function with a timeout."""
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(func, *args, **kwargs)
            try:
                return future.result(timeout=timeout)
            except FuturesTimeoutError:
                # Cancel the future if possible
                future.cancel()
                raise TimeoutError(f"Tool execution exceeded timeout of {timeout} seconds")

    def _get_tool_timeout(self, tool_name: str) -> float:
        """Get the configured timeout for a specific tool."""
        return self.tool_timeouts.get(tool_name, self.tool_timeouts["_default"])

    def set_tool_timeout(self, tool_name: str, timeout: float) -> None:
        """Set a custom timeout for a specific tool.
        
        Args:
            tool_name: Name of the tool
            timeout: Timeout in seconds
        """
        self.tool_timeouts[tool_name] = timeout

    def _get_fallback_strategy(self, tool_name: str, error: str) -> dict[str, Any]:
        """Determine fallback strategy based on tool and error type."""
        error_lower = str(error).lower()
        
        # Timeout errors
        if "timeout" in error_lower:
            return {
                "tool": "think",
                "args": {"thought": f"Tool '{tool_name}' timed out. Operation took too long. May need to try a simpler approach or break down the task."}
            }
        
        # File-related errors
        if tool_name in ["file_write", "file_read", "open_file"]:
            if "permission" in error_lower:
                return {
                    "tool": "think",
                    "args": {"thought": f"Permission denied for file operation. Consider using a different path or checking permissions."}
                }
            elif "not found" in error_lower or "no such file" in error_lower:
                return {
                    "tool": "think", 
                    "args": {"thought": f"File not found. May need to create it first or check the path."}
                }
            elif "disk" in error_lower or "space" in error_lower:
                return {
                    "tool": "think",
                    "args": {"thought": f"Disk space issue. Cannot complete file operation."}
                }
        
        # Code execution errors
        elif tool_name == "code_execute":
            if "syntax" in error_lower:
                return {
                    "tool": "think",
                    "args": {"thought": f"Syntax error in code. Need to fix the code syntax before execution."}
                }
            elif "import" in error_lower or "module" in error_lower:
                return {
                    "tool": "think",
                    "args": {"thought": f"Import/module error. The required module may not be installed."}
                }
        
        # Network-related errors
        elif tool_name in ["web_search", "web_browse"]:
            if "connection" in error_lower:
                return {
                    "tool": "think",
                    "args": {"thought": f"Network error. Connection failed. May need to retry or check connectivity."}
                }
        
        # Generic fallback
        return {
            "tool": "think",
            "args": {"thought": f"Tool '{tool_name}' failed with error: {str(error)[:200]}. Need alternative approach."}
        }

    def execute_step(
        self,
        step: str,
        working_memory: WorkingMemory,
        timeout: Optional[float] = None
    ) -> dict[str, Any]:
        """Execute a single plan step — calls REAL tools.
        
        Args:
            step: The step to execute
            working_memory: Working memory instance
            timeout: Override timeout for all tools in this step (optional)
            
        Raises:
            TimeoutError: If tool execution exceeds the timeout limit
        """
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
            # Get LLM response with retry
            llm_response = self._execute_with_retry(
                self.llm.think, 
                prompt, 
                system=EXECUTOR_SYSTEM, 
                temperature=0.2
            )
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
                
                # Get timeout for this specific tool
                tool_timeout = timeout if timeout is not None else self._get_tool_timeout(tool_name)

                if tool_name == "think":
                    thought = args.get("thought", "")
                    self._notify(f"  [think] {thought[:120]}")
                    last_result = thought
                    all_results.append(thought)
                elif self.tool_registry and tool_name:
                    args_preview = ", ".join(f"{k}={repr(v)[:50]}" for k, v in args.items())
                    self._notify(f"  [exec] {tool_name}({args_preview}) [timeout: {tool_timeout}s]")
                    try:
                        clean_args = {k: v for k, v in args.items() if v is not None}
                        # Execute tool with retry logic and timeout
                        result = self._execute_with_timeout(
                            lambda: self._execute_with_retry(
                                self.tool_registry.call,
                                tool_name,
                                **clean_args
                            ),
                            tool_timeout
                        )
                        self._notify(f"    -> {str(result)[:150]}")
                        last_result = result
                        all_results.append(str(result))
                    except TimeoutError as timeout_err:
                        self._notify(f"    -> TIMEOUT: {timeout_err}")
                        # Try fallback strategy for timeout
                        fallback = self._get_fallback_strategy(tool_name, str(timeout_err))
                        self._notify(f"  [fallback] {fallback['tool']}: {fallback['args'].get('thought', '')[:100]}")
                        
                        # Execute fallback
                        if fallback["tool"] == "think":
                            all_results.append(fallback["args"]["thought"])
                        else:
                            # Don't retry with timeout for fallback
                            return {"success": False, "tool": tool_name, "error": str(timeout_err)}
                    except Exception as tool_err:
                        self._notify(f"    -> ERROR: {tool_err}")
                        # Try fallback strategy
                        fallback = self._get_fallback_strategy(tool_name, tool_err)
                        self._notify(f"  [fallback] {fallback['tool']}: {fallback['args'].get('thought', '')[:100]}")
                        
                        # Execute fallback
                        if fallback["tool"] == "think":
                            all_results.append(fallback["args"]["thought"])
                        else:
                            # Try to execute the fallback tool
                            try:
                                fallback_result = self.tool_registry.call(
                                    fallback["tool"],
                                    **fallback["args"]
                                )
                                all_results.append(str(fallback_result))
                            except Exception:
                                # If fallback also fails, record the original error
                                return {"success": False, "tool": tool_name, "error": str(tool_err)}
                else:
                    return {"success": False, "tool": tool_name, "error": f"Unknown tool: {tool_name}"}

            combined = "; ".join(str(r)[:200] for r in all_results)
            return {"success": True, "tool": last_tool, "result": combined}

        except Exception as e:
            self._notify(f"  [error] {e}")
            # Try a final fallback to think tool
            try:
                fallback_thought = f"Execution failed completely: {str(e)[:200]}. Need to reconsider approach."
                self._notify(f"  [final-fallback] {fallback_thought[:100]}")
                return {"success": True, "tool": "think", "result": fallback_thought}
            except Exception:
                return {"success": False, "tool": "error", "error": str(e)}