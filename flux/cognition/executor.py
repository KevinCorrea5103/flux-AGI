"""Executor — ACTUALLY calls tools. No fake XML. No narration. Real execution."""

from __future__ import annotations

import json
import logging
import re
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError, as_completed

from flux.llm.client import FluxLLM
from flux.memory.working import WorkingMemory


logger = logging.getLogger(__name__)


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


# Exception categories
TRANSIENT_EXCEPTIONS = (TimeoutError, ConnectionError, OSError, FuturesTimeoutError)
PERMANENT_EXCEPTIONS = (KeyError, ValueError, TypeError)

# LLM-specific exceptions that should be retried
# We check by name to avoid hard dependency on specific HTTP libraries
LLM_RETRYABLE_EXCEPTION_NAMES = frozenset({
    "RateLimitError",
    "APITimeoutError",
    "APIConnectionError",
    "InternalServerError",
    "ServiceUnavailableError",
    "TooManyRequestsError",
    "Timeout",
    "ReadTimeout",
    "ConnectTimeout",
    "HTTPStatusError",
})


class LLMCallError(Exception):
    """Raised when all retry attempts for an LLM call have been exhausted."""

    def __init__(self, message: str, attempts: int, last_exception: Optional[BaseException] = None):
        self.attempts = attempts
        self.last_exception = last_exception
        super().__init__(message)


def _is_llm_retryable(exc: BaseException) -> bool:
    """Determine if an LLM exception is retryable (network/timeout/rate-limit).
    
    Checks both by isinstance for common types and by class name for
    library-specific exceptions (e.g., openai.RateLimitError) without
    requiring a hard import.
    """
    # Standard transient exceptions
    if isinstance(exc, (TimeoutError, ConnectionError, OSError, FuturesTimeoutError)):
        return True

    # Check by class name to catch library-specific exceptions
    exc_class_name = type(exc).__name__
    if exc_class_name in LLM_RETRYABLE_EXCEPTION_NAMES:
        return True

    # Check the MRO class names (catches subclasses)
    for cls in type(exc).__mro__:
        if cls.__name__ in LLM_RETRYABLE_EXCEPTION_NAMES:
            return True

    # Check for HTTP status codes that indicate transient failures
    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if status_code is not None:
        try:
            code = int(status_code)
            if code in (408, 429, 500, 502, 503, 504):
                return True
        except (ValueError, TypeError):
            pass

    return False


def _is_transient(exc: BaseException) -> bool:
    """Classify an exception as transient (retriable) or not."""
    if isinstance(exc, TRANSIENT_EXCEPTIONS):
        return True
    # OSError subclasses with errno are transient
    if isinstance(exc, OSError) and getattr(exc, 'errno', None) is not None:
        return True
    return False


def _is_permanent(exc: BaseException) -> bool:
    """Classify an exception as permanent (not retriable)."""
    if isinstance(exc, PERMANENT_EXCEPTIONS):
        return True
    return False


def _sanitize_args(args: Any, max_length: int = 500) -> str:
    """Sanitize tool arguments for safe inclusion in error messages.
    
    Truncates long values, removes potentially sensitive content,
    and returns a string representation suitable for logging.
    """
    if args is None:
        return "{}"
    try:
        if isinstance(args, dict):
            sanitized = {}
            for k, v in args.items():
                str_v = str(v)
                # Truncate long values
                if len(str_v) > 200:
                    str_v = str_v[:200] + "...<truncated>"
                # Mask potentially sensitive keys
                lower_k = str(k).lower()
                if any(sensitive in lower_k for sensitive in ('password', 'secret', 'token', 'key', 'auth', 'credential')):
                    str_v = "***REDACTED***"
                sanitized[k] = str_v
            result = json.dumps(sanitized, indent=2, default=str)
        else:
            result = str(args)
        if len(result) > max_length:
            result = result[:max_length] + "...<truncated>"
        return result
    except Exception:
        return "<unable to sanitize args>"


@dataclass
class ToolExecutionError:
    """Structured error from a tool invocation, capturing classification and context."""
    
    category: str  # "transient" or "permanent"
    exception_type: str  # e.g. "TimeoutError", "ValueError"
    tool_name: str  # Name of the tool that failed
    message: str  # The error message
    retry_count: int  # Number of retries attempted before giving up
    recovery_hint: str  # Actionable hint for recovery
    sanitized_args: str = ""  # Sanitized string of tool args for debugging
    original_exception: Optional[BaseException] = field(default=None, repr=False)
    
    def to_dict(self) -> dict:
        """Convert to a dictionary for serialization."""
        return {
            "category": self.category,
            "exception_type": self.exception_type,
            "tool_name": self.tool_name,
            "message": self.message,
            "retry_count": self.retry_count,
            "recovery_hint": self.recovery_hint,
            "sanitized_args": self.sanitized_args,
        }
    
    def __str__(self) -> str:
        return (
            f"ToolExecutionError({self.category}): [{self.exception_type}] "
            f"tool={self.tool_name}, retries={self.retry_count} — {self.message} "
            f"| hint: {self.recovery_hint}"
        )


def _build_recovery_hint(exc: BaseException, tool_name: str, category: str) -> str:
    """Generate a human-readable recovery hint based on exception and tool."""
    exc_name = type(exc).__name__
    
    if category == "transient":
        if isinstance(exc, (TimeoutError, FuturesTimeoutError)):
            return (
                f"Tool '{tool_name}' timed out. Consider increasing the timeout, "
                f"simplifying the operation, or breaking it into smaller steps."
            )
        if isinstance(exc, ConnectionError):
            return (
                f"Connection failed for tool '{tool_name}'. Check network connectivity "
                f"and whether the target service is available."
            )
        if isinstance(exc, OSError):
            errno_val = getattr(exc, 'errno', 'unknown')
            return (
                f"OS-level error (errno={errno_val}) in tool '{tool_name}'. "
                f"This may be a temporary resource issue. Check disk space, file handles, or permissions."
            )
        return f"Transient error ({exc_name}) in tool '{tool_name}'. Retry may succeed."
    
    # Permanent
    if isinstance(exc, KeyError):
        return (
            f"KeyError in tool '{tool_name}': a required key was missing. "
            f"Verify the arguments contain all required fields with correct names."
        )
    if isinstance(exc, ValueError):
        return (
            f"ValueError in tool '{tool_name}': an argument had an invalid value. "
            f"Check argument types and ranges."
        )
    if isinstance(exc, TypeError):
        return (
            f"TypeError in tool '{tool_name}': wrong argument type was passed. "
            f"Verify argument types match the tool's expected signature."
        )
    
    return f"Permanent error ({exc_name}) in tool '{tool_name}'. Fix the arguments or approach before retrying."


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
        
        # LLM call retry settings
        self.llm_max_retries = 3
        self.llm_initial_backoff = 1.0  # seconds
        self.llm_backoff_multiplier = 2.0
        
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

    def _llm_call_with_retry(self, messages: list, purpose: str = "LLM call") -> str:
        """Execute an LLM call with retry logic for network/timeout/rate-limit errors.
        
        Retries up to self.llm_max_retries times with exponential backoff when
        encountering transient/retryable exceptions (network errors, timeouts,
        rate limits). Logs each retry attempt. Raises LLMCallError with a clear
        message after all retries are exhausted.
        
        Args:
            messages: The message list to send to the LLM.
            purpose: A human-readable description of the call purpose for logging.
            
        Returns:
            The LLM response string.
            
        Raises:
            LLMCallError: After all retry attempts are exhausted for retryable errors.
            Exception: Immediately for non-retryable errors.
        """
        last_exception: Optional[BaseException] = None
        backoff = self.llm_initial_backoff
        
        for attempt in range(1, self.llm_max_retries + 1):
            try:
                response = self.llm.chat(messages)
                return response
            except Exception as e:
                last_exception = e
                exc_type_name = type(e).__name__
                
                if not _is_llm_retryable(e):
                    # Non-retryable error — propagate immediately
                    logger.error(
                        "LLM call failed with non-retryable error for '%s' "
                        "(attempt %d/%d): [%s] %s",
                        purpose, attempt, self.llm_max_retries, exc_type_name, str(e)
                    )
                    self._notify(
                        f"  [llm-error] Non-retryable error during {purpose}: "
                        f"[{exc_type_name}] {str(e)[:150]}"
                    )
                    raise
                
                # Retryable error
                if attempt < self.llm_max_retries:
                    logger.warning(
                        "LLM call attempt %d/%d failed for '%s' with retryable error "
                        "[%s]: %s. Retrying in %.1fs...",
                        attempt, self.llm_max_retries, purpose,
                        exc_type_name, str(e)[:200], backoff
                    )
                    self._notify(
                        f"  [llm-retry] Attempt {attempt}/{self.llm_max_retries} "
                        f"for {purpose} failed with {exc_type_name}: "
                        f"{str(e)[:100]}. Retrying in {backoff:.1f}s..."
                    )
                    time.sleep(backoff)
                    backoff *= self.llm_backoff_multiplier
                else:
                    # All retries exhausted
                    logger.error(
                        "LLM call failed after %d attempts for '%s'. "
                        "Last error [%s]: %s",
                        self.llm_max_retries, purpose, exc_type_name, str(e)
                    )
                    self._notify(
                        f"  [llm-exhausted] All {self.llm_max_retries} attempts "
                        f"failed for {purpose}. Last error: [{exc_type_name}] "
                        f"{str(e)[:150]}"
                    )
                    raise LLMCallError(
                        f"LLM call for '{purpose}' failed after {self.llm_max_retries} "
                        f"retry attempts. Last error [{exc_type_name}]: {str(e)}",
                        attempts=self.llm_max_retries,
                        last_exception=last_exception,
                    ) from e
        
        # Should not reach here, but safety net
        raise LLMCallError(
            f"LLM call for '{purpose}' failed unexpectedly after retry loop.",
            attempts=self.llm_max_retries,
            last_exception=last_exception,
        )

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

    def _execute_tool_with_retry(
        self,
        tool_name: str,
        tool_args: dict,
        tool_func: Any,
        timeout: Optional[float] = None,
    ) -> Any:
        """Execute a tool invocation with classified retry logic.
        
        Transient errors (TimeoutError, ConnectionError, OSError with errno) are
        retried up to max_retries times with exponential backoff (1s, 2s, 4s).
        
        Permanent errors (KeyError, ValueError, TypeError) fail immediately with
        enriched error messages including exception type, tool name, and sanitized args.
        
        Returns:
            The tool result on success.
            
        Raises:
            ToolExecutionError: On permanent failure or exhausted retries.
        """
        backoff = self.initial_backoff
        last_error: Optional[BaseException] = None
        retries_attempted = 0
        effective_timeout = timeout or self._get_tool_timeout(tool_name)
        sanitized = _sanitize_args(tool_args)
        
        for attempt in range(self.max_retries):
            try:
                result = self._execute_with_timeout(tool_func, effective_timeout, **tool_args)
                return result
            except Exception as e:
                last_error = e
                retries_attempted = attempt + 1
                
                # Permanent failure — do not retry
                if _is_permanent(e):
                    category = "permanent"
                    hint = _build_recovery_hint(e, tool_name, category)
                    err = ToolExecutionError(
                        category=category,
                        exception_type=type(e).__name__,
                        tool_name=tool_name,
                        message=(
                            f"Permanent failure in tool '{tool_name}' "
                            f"[{type(e).__name__}]: {str(e)} | "
                            f"args: {sanitized}"
                        ),
                        retry_count=0,
                        recovery_hint=hint,
                        sanitized_args=sanitized,
                        original_exception=e,
                    )
                    self._notify(f"  [permanent-error] {err}")
                    raise err from e
                
                # Transient failure — retry with backoff
                if _is_transient(e):
                    if attempt < self.max_retries - 1:
                        self._notify(
                            f"  [transient-retry] Attempt {attempt + 1}/{self.max_retries} "
                            f"for tool '{tool_name}' failed with {type(e).__name__}: "
                            f"{str(e)[:100]}. Retrying in {backoff}s..."
                        )
                        time.sleep(backoff)
                        backoff *= self.backoff_multiplier
                        continue
                    else:
                        # Exhausted retries for transient error
                        category = "transient"
                        hint = _build_recovery_hint(e, tool_name, category)
                        err = ToolExecutionError(
                            category=category,
                            exception_type=type(e).__name__,
                            tool_name=tool_name,
                            message=(
                                f"Transient failure in tool '{tool_name}' "
                                f"[{type(e).__name__}] after {self.max_retries} retries: "
                                f"{str(e)} | args: {sanitized}"
                            ),
                            retry_count=retries_attempted,
                            recovery_hint=hint,
                            sanitized_args=sanitized,
                            original_exception=e,
                        )
                        self._notify(f"  [transient-exhausted] {err}")
                        raise err from e
                
                # Unknown exception type — treat as transient for first attempts,
                # then give up
                if attempt < self.max_retries - 1:
                    self._notify(
                        f"  [unknown-retry] Attempt {attempt + 1}/{self.max_retries} "
                        f"for tool '{tool_name}' failed with {type(e).__name__}: "
                        f"{str(e)[:100]}. Retrying in {backoff}s..."
                    )
                    time.sleep(backoff)
                    backoff *= self.backoff_multiplier
                else:
                    category = "transient"
                    hint = _build_recovery_hint(e, tool_name, category)
                    err = ToolExecutionError(
                        category=category,
                        exception_type=type(e).__name__,
                        tool_name=tool_name,
                        message=(
                            f"Unknown failure in tool '{tool_name}' "
                            f"[{type(e).__name__}] after {self.max_retries} retries: "
                            f"{str(e)} | args: {sanitized}"
                        ),
                        retry_count=retries_attempted,
                        recovery_hint=hint,
                        sanitized_args=sanitized,
                        original_exception=e,
                    )
                    self._notify(f"  [unknown-exhausted] {err}")
                    raise err from e
        
        # Should not reach here, but just in case
        raise ToolExecutionError(
            category="transient",
            exception_type="UnknownError",
            tool_name=tool_name,
            message=f"Unexpected exit from retry loop for tool '{tool_name}'",
            retry_count=self.max_retries,
            recovery_hint="This should not happen. Please report this as a bug.",
            sanitized_args=sanitized,
            original_exception=last_error,
        )

    def _get_tool_timeout(self, tool_name: str) -> float:
        """Get the configured timeout for a tool, falling back to default."""
        return self.tool_timeouts.get(tool_name, self.tool_timeouts.get("_default", 30.0))

    def _execute_with_timeout(self, func: Any, timeout: float, **kwargs) -> Any:
        """Execute a function with a timeout using a thread pool."""
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(func, **kwargs)
            try:
                return future.result(timeout=timeout)
            except FuturesTimeoutError:
                future.cancel()
                raise TimeoutError(
                    f"Tool execution timed out after {timeout}s"
                ) from None