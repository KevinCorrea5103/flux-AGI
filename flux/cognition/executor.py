"""Executor — ACTUALLY calls tools. No fake XML. No narration. Real execution."""

from __future__ import annotations

import json
import re
import time
import traceback
from typing import Any, Dict, List, Optional
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError, as_completed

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
        self.max_parallel_workers = 4  # max concurrent tool executions
        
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

    def execute_parallel(
        self,
        tool_calls: List[dict],
        timeout: Optional[float] = None
    ) -> List[dict]:
        """Execute a batch of independent tool calls concurrently.
        
        Takes a list of tool call dicts, each with:
          - "step": str — the step description
          - "step_index": int (optional) — original index for ordering
          - "working_memory": WorkingMemory instance
          - "timeout": float (optional) — per-call timeout override
        
        Returns a list of result dicts in the same order as input, each with:
          - "step": str — the original step description
          - "step_index": int — the original index (if provided)
          - "success": bool
          - "tool": str — the tool that was called
          - "result": str (on success)
          - "error": str (on failure)
        
        Args:
            tool_calls: List of tool call specifications
            timeout: Global timeout override for all calls (optional)
        
        Returns:
            List of result dicts in the same order as input
        """
        if not tool_calls:
            return []
        
        # For a single call, just execute directly (no overhead of thread pool)
        if len(tool_calls) == 1:
            call = tool_calls[0]
            step = call.get("step", "")
            wm = call.get("working_memory")
            call_timeout = timeout or call.get("timeout")
            result = self.execute_step(step, wm, timeout=call_timeout)
            result["step"] = step
            result["step_index"] = call.get("step_index", 0)
            return [result]
        
        num_workers = min(len(tool_calls), self.max_parallel_workers)
        self._notify(f"⚡ Executing {len(tool_calls)} steps in parallel (workers: {num_workers})")
        
        results: List[Optional[dict]] = [None] * len(tool_calls)
        
        def _run_single(index: int, call: dict) -> tuple:
            """Run a single tool call and return (index, result)."""
            step = call.get("step", "")
            wm = call.get("working_memory")
            call_timeout = timeout or call.get("timeout")
            try:
                result = self.execute_step(step, wm, timeout=call_timeout)
            except Exception as e:
                result = {"success": False, "tool": "error", "error": str(e)}
            result["step"] = step
            result["step_index"] = call.get("step_index", index)
            return (index, result)
        
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            futures = {
                pool.submit(_run_single, i, call): i
                for i, call in enumerate(tool_calls)
            }
            
            for future in as_completed(futures):
                original_index = futures[future]
                try:
                    idx, result = future.result()
                    results[idx] = result
                except Exception as e:
                    call = tool_calls[original_index]
                    results[original_index] = {
                        "success": False,
                        "tool": "error",
                        "error": str(e),
                        "step": call.get("step", ""),
                        "step_index": call.get("step_index", original_index),
                    }
        
        # Ensure no None entries (defensive)
        for i, r in enumerate(results):
            if r is None:
                results[i] = {
                    "success": False,
                    "tool": "error",
                    "error": "Unknown error: no result collected",
                    "step": tool_calls[i].get("step", ""),
                    "step_index": tool_calls[i].get("step_index", i),
                }
        
        self._notify(f"⚡ Parallel batch complete: {sum(1 for r in results if r.get('success'))} succeeded, "
                      f"{sum(1 for r in results if not r.get('success'))} failed")
        
        return results

    def execute_plan(
        self,
        steps: List[dict | str],
        working_memory: WorkingMemory,
        timeout: Optional[float] = None
    ) -> List[dict]:
        """Execute a full plan, automatically parallelizing independent steps.
        
        Steps can be either:
          - Simple strings (executed sequentially)
          - Dicts with keys: "step" (str), "depends_on" (list[int], optional), "id" (int, optional)
        
        Steps with no unresolved dependencies are batched and run in parallel.
        
        Args:
            steps: List of plan steps (strings or dicts with dependency info)
            working_memory: Working memory instance
            timeout: Global timeout override
            
        Returns:
            List of result dicts, one per step, in order
        """
        if not steps:
            return []
        
        # Normalize steps to a uniform format
        normalized: List[dict] = []
        for i, step in enumerate(steps):
            if isinstance(step, str):
                normalized.append({
                    "id": i,
                    "step": step,
                    "depends_on": [i - 1] if i > 0 else [],  # sequential by default
                })
            elif isinstance(step, dict):
                normalized.append({
                    "id": step.get("id", i),
                    "step": step.get("step", str(step)),
                    "depends_on": step.get("depends_on", [i - 1] if i > 0 else []),
                })
            else:
                normalized.append({
                    "id": i,
                    "step": str(step),
                    "depends_on": [i - 1] if i > 0 else [],
                })
        
        all_results: Dict[int, dict] = {}
        completed_ids: set = set()
        remaining_ids: set = {s["id"] for s in normalized}
        step_map: Dict[int, dict] = {s["id"]: s for s in normalized}
        
        iteration = 0
        max_iterations = len(normalized) + 5  # safety guard
        
        while remaining_ids and iteration < max_iterations:
            iteration += 1
            
            # Find all steps whose dependencies are fully resolved
            ready = []
            for sid in list(remaining_ids):
                s = step_map[sid]
                deps = s.get("depends_on", [])
                # A step is ready if all its dependencies are completed
                if all(d in completed_ids for d in deps):
                    ready.append(s)
            
            if not ready:
                # No steps are ready but some remain — likely a dependency cycle or
                # references to non-existent step IDs. Force-execute remaining sequentially.
                self._notify("⚠️  Dependency deadlock detected, executing remaining steps sequentially")
                for sid in sorted(remaining_ids):
                    s = step_map[sid]
                    result = self.execute_step(s["step"], working_memory, timeout=timeout)
                    result["step"] = s["step"]
                    result["step_index"] = s["id"]
                    all_results[s["id"]] = result
                    completed_ids.add(s["id"])
                    remaining_ids.discard(s["id"])
                    # Store result in working memory
                    if result.get("success") and result.get("result"):
                        working_memory.add(f"step_{s['id']}_result", str(result["result"])[:500])
                break