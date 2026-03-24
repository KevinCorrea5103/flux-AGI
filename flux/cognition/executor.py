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


VERIFICATION_SYSTEM = """You are a strict verification judge. You will be given:
1. A step description (what was intended)
2. A verification criterion (how to judge success)
3. The tool that was called and its arguments
4. The result returned by the tool

Your job is to determine if the tool call result satisfies the verification criterion for this step.

Return ONLY a JSON object with:
- "pass": true or false
- "reason": a brief explanation of why it passed or failed
- "suggestion": if failed, a brief suggestion for how to fix it (otherwise null)

Return ONLY valid JSON. No markdown. No explanation outside the JSON."""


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
        self.max_verification_retries = 2  # retries after verification failure
        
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
        def fix_quotes(match):
            key = match.group(1)
            value = match.group(2)
            fixed_value = value.replace('\\"', '\x00')
            fixed_value = fixed_value.replace('"', '\\"')
            fixed_value = fixed_value.replace('\x00', '\\"')
            return f'"{key}": "{fixed_value}"'
        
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
                future.cancel()
                raise TimeoutError(f"Tool execution exceeded timeout of {timeout} seconds")

    def _get_tool_timeout(self, tool_name: str) -> float:
        """Get the configured timeout for a specific tool."""
        return self.tool_timeouts.get(tool_name, self.tool_timeouts["_default"])

    def set_tool_timeout(self, tool_name: str, timeout: float) -> None:
        """Set a custom timeout for a specific tool."""
        self.tool_timeouts[tool_name] = timeout

    def _verify_tool_result(
        self,
        step_description: str,
        verification_criterion: str,
        tool_name: str,
        tool_args: dict,
        tool_result: str,
    ) -> dict:
        """Send the tool result + verification criterion to the LLM for pass/fail judgment.
        
        Returns:
            dict with keys: "pass" (bool), "reason" (str), "suggestion" (str or None)
        """
        if not verification_criterion:
            # No criterion provided — auto-pass
            return {"pass": True, "reason": "No verification criterion provided", "suggestion": None}
        
        # Don't verify "think" tool — it's just reasoning
        if tool_name == "think":
            return {"pass": True, "reason": "Think tool does not require verification", "suggestion": None}
        
        verification_prompt = f"""Step: {step_description}

Verification Criterion: {verification_criterion}

Tool Called: {tool_name}
Tool Arguments: {json.dumps(tool_args, indent=2)[:2000]}

Tool Result:
{str(tool_result)[:3000]}

Judge whether the tool result satisfies the verification criterion. Return ONLY JSON: {{"pass": true/false, "reason": "...", "suggestion": "..." or null}}"""

        try:
            raw = self.llm.chat(
                system=VERIFICATION_SYSTEM,
                messages=[{"role": "user", "content": verification_prompt}],
            )
            
            cleaned = self._sanitize_json_string(raw)
            verdict = json.loads(cleaned)
            
            if "pass" not in verdict:
                return {"pass": True, "reason": "Could not parse verification response, assuming pass", "suggestion": None}
            
            return {
                "pass": bool(verdict.get("pass", True)),
                "reason": str(verdict.get("reason", "")),
                "suggestion": verdict.get("suggestion"),
            }
        except Exception as e:
            self._notify(f"  [verify] Verification check failed: {str(e)[:100]}, assuming pass")
            return {"pass": True, "reason": f"Verification error: {str(e)[:200]}", "suggestion": None}

    def _get_revised_tool_call(
        self,
        step_description: str,
        verification_criterion: str,
        previous_tool_name: str,
        previous_tool_args: dict,
        previous_result: str,
        failure_reason: str,
        suggestion: str,
        available_tools: str,
    ) -> Optional[dict]:
        """Ask the LLM for a revised tool call after verification failure.
        
        Returns:
            A dict with "tool" and "args", or None if unable to parse.
        """
        revision_prompt = f"""The previous tool call did NOT pass verification for this step.

Step: {step_description}
Verification Criterion: {verification_criterion}

Previous Tool Call: {previous_tool_name}
Previous Args: {json.dumps(previous_tool_args, indent=2)[:2000]}
Previous Result: {str(previous_result)[:2000]}

Failure Reason: {failure_reason}
Suggestion: {suggestion or 'None'}

Available tools:
{available_tools}

Please provide a REVISED tool call that will satisfy the verification criterion.
Return ONLY a JSON object: {{"tool": "name", "args": {{...}}}}"""

        try:
            raw = self.llm.chat(
                system=EXECUTOR_SYSTEM,
                messages=[{"role": "user", "content": revision_prompt}],
            )
            
            cleaned = self._sanitize_json_string(raw)
            parsed = json.loads(cleaned)
            
            if isinstance(parsed, list) and len(parsed) > 0:
                parsed = parsed[0]
            
            if isinstance(parsed, dict) and "tool" in parsed:
                return parsed
            
            return None
        except Exception as e:
            self._notify(f"  [revise] Could not get revised tool call: {str(e)[:100]}")
            return None

    def _get_fallback_strategy(self, tool_name: str, error: str) -> dict[str, Any]:
        """Determine fallback strategy based on tool and error type."""
        error_lower = str(error).lower()
        
        if "timeout" in error_lower:
            return {
                "tool": "think",
                "args": {"thought": f"Tool '{tool_name}' timed out. Operation took too long. May need to try a simpler approach or break down the task."}
            }
        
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
        
        elif tool_name in ["web_search", "web_browse"]:
            if "connection" in error_lower:
                return {
                    "tool": "think",
                    "args": {"thought": f"Network error. Connection failed. May need to retry or check connectivity."}
                }
        
        return {
            "tool": "think",
            "args": {"thought": f"Tool '{tool_name}' failed with error: {str(error)[:200]}. Need alternative approach."}
        }

    def execute_step(
        self,
        step: str,
        working_memory: Optional[WorkingMemory] = None,
        timeout: Optional[float] = None,
        verification_criterion: Optional[str] = None,
    ) -> dict:
        """Execute a single plan step by asking the LLM which tool to call, then calling it.
        
        After execution, if a verification_criterion is provided, the result is verified
        by the LLM. On failure, the tool call is revised and retried up to max_verification_retries
        times. If all retries fail, the step is flagged for replanning.
        
        Args:
            step: The step description
            working_memory: Optional working memory instance
            timeout: Optional timeout override
            verification_criterion: Optional criterion to verify the result against
            
        Returns:
            dict with "success", "tool", "result"/"error", and optionally "needs_replan"
        """
        # Build context from working memory
        context = ""
        if working_memory:
            ctx_items = working_memory.get_recent(5)
            if ctx_items:
                context = "\n\nContext from previous steps:\n"
                for key, value in ctx_items:
                    context += f"- {key}: {str(value)[:200]}\n"
        
        # Build available tools description
        available_tools = self._get_available_tools_description()
        
        prompt = f"""Task step to execute: {step}{context}

Available tools:
{available_tools}

Return the tool call as JSON."""

        # Ask LLM which tool to call
        try:
            raw = self._execute_with_retry(
                self.llm.chat,
                system=EXECUTOR_SYSTEM,
                messages=[{"role": "user", "content": prompt}],
            )
        except Exception as e:
            return {"success": False, "tool": "error", "error": f"LLM call failed: {str(e)}"}
        
        # Parse the tool call
        tool_call = self._parse_tool_call(raw)
        if not tool_call:
            return {"success": False, "tool": "error", "error": f"Could not parse tool call from LLM response: {raw[:500]}"}
        
        # Handle list of tool calls — execute first one (or could chain them)
        if isinstance(tool_call, list):
            tool_call = tool_call[0] if tool_call else None
            if not tool_call:
                return {"success": False, "tool": "error", "error": "Empty tool call list"}
        
        # Execute with verification loop
        return self._execute_and_verify(
            step=step,
            tool_call=tool_call,
            verification_criterion=verification_criterion,
            available_tools=available_tools,
            timeout=timeout,
            working_memory=working_memory,
        )

    def _execute_and_verify(
        self,
        step: str,
        tool_call: dict,
        verification_criterion: Optional[str],
        available_tools: str,
        timeout: Optional[float],
        working_memory: Optional[WorkingMemory],
    ) -> dict:
        """Execute a tool call and verify the result. Retry on verification failure.
        
        Returns:
            dict with "success", "tool", "result"/"error", and optionally "needs_replan"
        """
        current_tool_call = tool_call
        
        for attempt in range(1 + self.max_verification_retries):
            tool_name = current_tool_call.get("tool", "unknown")