"""Executor — ACTUALLY calls tools. No fake XML. No narration. Real execution."""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import logging
import os
import random
import re
import threading
import time
import traceback
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple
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


class LRUCache:
    """Thread-safe LRU cache with a configurable maximum size.
    
    Uses an OrderedDict to maintain insertion/access order and evicts
    the least-recently-used entry when the cache exceeds max_size.
    """

    def __init__(self, max_size: int = 128):
        self._cache: OrderedDict[str, str] = OrderedDict()
        self._max_size = max_size
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    def get(self, key: str) -> Optional[str]:
        """Retrieve a value from the cache, moving it to the end (most recent).
        
        Returns None if the key is not found.
        """
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                self._hits += 1
                return self._cache[key]
            self._misses += 1
            return None

    def put(self, key: str, value: str) -> None:
        """Insert or update a value in the cache, evicting LRU if necessary."""
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                self._cache[key] = value
            else:
                self._cache[key] = value
                if len(self._cache) > self._max_size:
                    self._cache.popitem(last=False)

    def clear(self) -> None:
        """Clear all entries from the cache."""
        with self._lock:
            self._cache.clear()
            self._hits = 0
            self._misses = 0

    @property
    def stats(self) -> Dict[str, int]:
        """Return cache hit/miss statistics."""
        with self._lock:
            return {
                "hits": self._hits,
                "misses": self._misses,
                "size": len(self._cache),
                "max_size": self._max_size,
            }

    def __len__(self) -> int:
        with self._lock:
            return len(self._cache)

    def __repr__(self) -> str:
        with self._lock:
            return (
                f"LRUCache(size={len(self._cache)}, max_size={self._max_size}, "
                f"hits={self._hits}, misses={self._misses})"
            )


def _compute_cache_key(messages: list) -> str:
    """Compute a deterministic hash key for a list of LLM messages.
    
    Serializes the messages to a canonical JSON string and returns
    the SHA-256 hex digest. This ensures that identical prompts
    (same system message, same user content, same tool list) produce
    the same cache key.
    """
    try:
        canonical = json.dumps(messages, sort_keys=True, ensure_ascii=True, default=str)
    except (TypeError, ValueError):
        # Fallback: use repr if JSON serialization fails
        canonical = repr(messages)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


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


@dataclass
class ToolEntry:
    """Represents a registered tool with its callable and metadata."""
    name: str
    func: Callable
    description: str = ""
    timeout: Optional[float] = None
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:
        return f"ToolEntry(name={self.name!r}, description={self.description!r}, tags={self.tags!r})"


class ToolRegistry:
    """Dynamic registry for tool functions.
    
    Allows tools to be registered, unregistered, discovered, listed, and looked
    up at runtime. Supports both direct registration calls and a decorator pattern.
    
    The registry is thread-safe: all mutations and reads are protected by a
    reentrant lock so tools can be added/removed from any thread.
    
    Usage:
        registry = ToolRegistry()
        
        # Register via method call
        registry.register("my_tool", my_func, description="Does something", timeout=10.0)
        
        # Register via decorator
        @registry.tool("my_tool", description="Does something", timeout=10.0)
        def my_tool_func(**kwargs):
            ...
        
        # Look up a tool
        entry = registry.get_tool("my_tool")
        
        # List all tools
        all_tools = registry.list_tools()
        
        # Discover tools from a module
        registry.discover("my_package.tools")
        
        # Unregister
        registry.unregister("my_tool")
    """

    # Module-level attribute that discover() looks for on functions
    TOOL_MARKER_ATTR = "_flux_tool_meta"

    def __init__(self) -> None:
        self._tools: Dict[str, ToolEntry] = {}
        self._lock = threading.RLock()
        self._listeners: List[Callable[[str, str, Optional[ToolEntry]], None]] = []

    # ------------------------------------------------------------------
    # Event listeners
    # ------------------------------------------------------------------

    def add_listener(
        self, callback: Callable[[str, str, Optional[ToolEntry]], None]
    ) -> None:
        """Register a listener that is called on registry changes.
        
        The callback receives (event_type, tool_name, tool_entry) where
        event_type is one of "register", "unregister", or "replace".
        tool_entry is the new ToolEntry for register/replace, or None for
        unregister.
        """
        with self._lock:
            self._listeners.append(callback)

    def remove_listener(
        self, callback: Callable[[str, str, Optional[ToolEntry]], None]
    ) -> None:
        """Remove a previously added listener."""
        with self._lock:
            self._listeners.remove(callback)

    def _notify_listeners(
        self, event: str, name: str, entry: Optional[ToolEntry]
    ) -> None:
        """Fire all registered listeners (called while lock is held)."""
        for cb in self._listeners:
            try:
                cb(event, name, entry)
            except Exception:
                logger.debug(
                    "Listener %r raised an exception on event '%s' for tool '%s'",
                    cb, event, name, exc_info=True,
                )

    # ------------------------------------------------------------------
    # Core CRUD
    # ------------------------------------------------------------------

    def register(
        self,
        name: str,
        func: Callable,
        description: str = "",
        timeout: Optional[float] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        *,
        replace: bool = False,
    ) -> ToolEntry:
        """Register a tool function under the given name.
        
        Args:
            name: Unique name for the tool.
            func: The callable that implements the tool.
            description: Human-readable description of what the tool does.
            timeout: Optional timeout override in seconds for this tool.
            tags: Optional list of string tags for categorisation / filtering.
            metadata: Optional dict of arbitrary metadata attached to the tool.
            replace: If True, silently replace an existing tool with the same
                     name instead of raising ValueError.
            
        Returns:
            The newly created ToolEntry.
            
        Raises:
            ValueError: If a tool with the same name is already registered and
                        replace is False.
        """
        with self._lock:
            if name in self._tools and not replace:
                raise ValueError(
                    f"Tool '{name}' is already registered. "
                    f"Use unregister() first or pass replace=True to overwrite."
                )
            event = "replace" if name in self._tools else "register"
            entry = ToolEntry(
                name=name,
                func=func,
                description=description,
                timeout=timeout,
                tags=list(tags) if tags else [],
                metadata=dict(metadata) if metadata else {},
            )
            self._tools[name] = entry
            logger.debug("Registered tool: %s (event=%s)", name, event)
            self._notify_listeners(event, name, entry)
            return entry

    def unregister(self, name: str) -> ToolEntry:
        """Remove a tool from the registry.
        
        Args:
            name: The name of the tool to remove.
            
        Returns:
            The removed ToolEntry.
            
        Raises:
            KeyError: If no tool with that name is registered.
        """
        with self._lock:
            if name not in self._tools:
                raise KeyError(f"Tool '{name}' is not registered.")
            entry = self._tools.pop(name)
            logger.debug("Unregistered tool: %s", name)
            self._notify_listeners("unregister", name, None)
            return entry

    def get_tool(self, name: str) -> Optional[ToolEntry]:
        """Look up a tool by name.
        
        Args:
            name: The tool name to look up.
            
        Returns:
            The ToolEntry if found, or None if not registered.
        """
        with self._lock:
            return self._tools.get(name)

    def has_tool(self, name: str) -> bool:
        """Check whether a tool is registered.
        
        Args:
            name: The tool name to check.
            
        Returns:
            True if the tool is registered, False otherwise.
        """
        with self._lock:
            return name in self._tools

    # ------------------------------------------------------------------
    # Listing / querying
    # ------------------------------------------------------------------

    def list_tools(
        self,
        *,
        tags: Optional[List[str]] = None,
        name_pattern: Optional[str] = None,
    ) -> List[ToolEntry]:
        """Return a list of all registered tool entries, optionally filtered.
        
        Args:
            tags: If provided, only return tools that have *all* of the
                  specified tags.
            name_pattern: If provided, only return tools whose name matches
                          this regex pattern.
        
        Returns:
            List of ToolEntry objects matching the filters.
        """
        with self._lock:
            entries = list(self._tools.values())

        # Apply filters outside the lock to minimise hold time
        if tags:
            required = set(tags)
            entries = [e for e in entries if required.issubset(set(e.tags))]

        if name_pattern:
            compiled = re.compile(name_pattern)
            entries = [e for e in entries if compiled.search(e.name)]

        return entries

    def tool_names(self) -> List[str]:
        """Return a sorted list of all registered tool names."""
        with self._lock:
            return sorted(self._tools.keys())

    # ------------------------------------------------------------------
    # Discovery
    # ------------------------------------------------------------------

    def discover(
        self,
        module_or_path: str,
        *,
        prefix: str = "",
        replace: bool = False,
    ) -> List[ToolEntry]:
        """Auto-discover and register tools from a Python module.
        
        Scans the given module (imported by dotted path) for:
        1. Functions decorated with ``@flux_tool`` (i.e. having the
           ``_flux_tool_meta`` attribute).
        2. Functions whose name starts with ``tool_`` — these are registered
           using the function name (with the ``tool_`` prefix stripped and
           an optional *prefix* prepended).
        
        Args:
            module_or_path: Dotted module path (e.g. ``"mypackage.tools"``).
            prefix: Optional prefix to prepend to discovered tool names
                    (e.g. ``"mypackage."``).
            replace: If True, silently replace existing tools with the same name.
        
        Returns:
            A list of ToolEntry objects that were registered during discovery.
            
        Raises:
            ImportError: If the module cannot be imported.
        """
        mod = importlib.import_module(module_or_path)
        registered: List[ToolEntry] = []

        for attr_name in dir(mod):
            obj = getattr(mod, attr_name, None)
            if obj is None or not callable(obj):
                continue

            meta = getattr(obj, self.TOOL_MARKER_ATTR, None)
            if meta is not None:
                # Decorated with @flux_tool
                tool_name = prefix + meta.get("name", attr_name)
                description = meta.get("description", "")
                timeout = meta.get("timeout", None)
                tags = meta.get("tags", [])
                tool_metadata = meta.get("metadata", {})
            elif attr_name.startswith("tool_"):
                # Convention-based discovery
                tool_name = prefix + attr_name[len("tool_"):]
                description = (inspect.getdoc(obj) or "").split("\n")[0]
                timeout = None
                tags = []
                tool_metadata = {}
            else:
                continue

            try:
                entry = self.register(
                    tool_name,
                    obj,
                    description=description,
                    timeout=timeout,
                    tags=tags,
                    metadata=tool_metadata,
                    replace=replace,
                )
                registered.append(entry)
                logger.info(
                    "Discovered and registered tool '%s' from module '%s'",
                    tool_name, module_or_path,
                )
            except ValueError:
                logger.debug(
                    "Skipping already-registered tool '%s' during discovery "
                    "from '%s' (replace=False)",
                    tool_name, module_or_path,
                )

        return registered

    # ------------------------------------------------------------------
    # Decorator
    # ------------------------------------------------------------------

    def tool(
        self,
        name: str,
        description: str = "",
        timeout: Optional[float] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Callable:
        """Decorator to register a function as a tool.
        
        Usage:
            @registry.tool("my_tool", description="Does X")
            def my_tool(**kwargs):
                ...
        
        Args:
            name: Unique name for the tool.
            description: Human-readable description.
            timeout: Optional timeout override in seconds.
            tags: Optional list of tags.
            metadata: Optional metadata dict.
            
        Returns:
            A decorator that registers the function and returns it unchanged.
        """
        def decorator(func: Callable) -> Callable:
            self.register(
                name, func,
                description=description,
                timeout=timeout,
                tags=tags,
                metadata=metadata,
            )
            return func
        return decorator

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __contains__(self, name: str) -> bool:
        with self._lock:
            return name in self._tools

    def __len__(self) -> int:
        with self._lock:
            return len(self._tools)

    def __repr__(self) -> str:
        with self._lock:
            tool_names = list(self._tools.keys())
        return f"ToolRegistry(tools={tool_names})"


def flux_tool(
    name: str,
    description: str = "",
    timeout: Optional[float] = None,
    tags: Optional[List[str]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Callable:
    """Standalone decorator that marks a function for discovery by ToolRegistry.discover().
    
    This does NOT register the function immediately — it only attaches metadata
    so that ``ToolRegistry.discover()`` can find and register it later.
    
    Usage:
        @flux_tool("my_tool", description="Does X", tags=["io"])
        def my_tool(**kwargs):
            ...
    """
    def decorator(func: Callable) -> Callable:
        setattr(func, ToolRegistry.TOOL_MARKER_ATTR, {
            "name": name,
            "description": description,
            "timeout": timeout,
            "tags": list(tags) if tags else [],
            "metadata": dict(metadata) if metadata else {},
        })
        return func
    return decorator


def _compute_backoff_with_jitter(base_backoff: float, attempt: int, multiplier: float = 2.0, max_jitter_fraction: float = 0.5) -> float:
    """Compute exponential backoff with jitter for a given attempt.

    Args:
        base_backoff: The initial backoff duration in seconds.
        attempt: Zero-based attempt index (0 for the first retry wait).
        multiplier: Multiplicative factor applied per attempt.
        max_jitter_fraction: Maximum fraction of the computed delay to add as jitter.

    Returns:
        The backoff duration in seconds, including random jitter.
    """
    delay = base_backoff * (multiplier ** attempt)
    jitter = random.uniform(0, max_jitter_fraction * delay)
    return delay + jitter


class Executor:
    """Executes plan steps by calling REAL tools. Shows progress."""

    def __init__(self, llm: FluxLLM, tool_registry: Any = None):
        self.llm = llm
        # Accept either a ToolRegistry instance or a legacy registry object
        if isinstance(tool_registry, ToolRegistry):
            self._registry = tool_registry
        else:
            self._registry = ToolRegistry()
            # If a legacy registry was passed, try to adapt it
            if tool_registry is not None:
                self._legacy_tool_registry = tool_registry
            else:
                self._legacy_tool_registry = None
        self.on_action: Any = None  # callback for live progress
        self.max_retries = 3
        self.initial_backoff = 1.0  # seconds
        self.backoff_multiplier = 2.0
        self.max_parallel_workers = 4  # max concurrent tool executions
        self.max_verification_retries = 2  # retries after verification failure
        
        # Per-tool-call retry settings (wraps each individual tool invocation)
        self.tool_call_max_retries = 3
        self.tool_call_initial_backoff = 1.0  # seconds
        self.tool_call_backoff_multiplier = 2.0
        
        # LLM call retry settings
        self.llm_max_retries = 3
        self.llm_initial_backoff = 1.0  # seconds
        self.llm_backoff_multiplier = 2.0
        
        # LLM response cache — avoids duplicate API calls for identical prompts
        self._llm_cache = LRUCache(max_size=128)
        self._llm_cache_enabled = True  # Can be toggled off if needed
        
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

    @property
    def registry(self) -> ToolRegistry:
        """Access the tool registry for registering/querying tools."""
        return self._registry

    @property
    def llm_cache(self) -> LRUCache:
        """Access the LLM response cache for inspection or management."""
        return self._llm_cache

    def clear_llm_cache(self) -> None:
        """Clear the LLM response cache."""
        self._llm_cache.clear()
        logger.debug("LLM response cache cleared")

    def _resolve_tool(self, tool_name: str) -> Optional[Callable]:
        """Resolve a tool name to its callable function.
        
        First checks the ToolRegistry, then falls back to the legacy
        tool_registry if one was provided.
        
        Args:
            tool_name: The name of the tool to resolve.
            
        Returns:
            The callable for the tool, or None if not found.
        """
        # Check the new ToolRegistry first
        entry = self._registry.get_tool(tool_name)
        if entry is not None:
            return entry.func
        
        # Fall back to legacy tool_registry if available
        if hasattr(self, '_legacy_tool_registry') and self._legacy_tool_registry is not None:
            # Legacy registries might have various interfaces
            # Try common patterns
            if hasattr(self._legacy_tool_registry, 'get_tool'):
                result = self._legacy_tool_registry.get_tool(tool_name)
                if result is not None:
                    # Could be a callable or a ToolEntry-like object
                    if callable(result):
                        return result
                    if hasattr(result, 'func') and callable(result.func):
                        return result.func
            if hasattr(self._legacy_tool_registry, 'get'):
                result = self._legacy_tool_registry.get(tool_name)
                if result is not None and callable(result):
                    return result
            # Try dict-like access
            try:
                result = self._legacy_tool_registry[tool_name]
                if callable(result):
                    return result
            except (KeyError, TypeError):
                pass
        
        return None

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
        """Execute an LLM call with caching and retry logic.
        
        First checks the in-memory LRU cache for an identical prompt (same
        messages). If a cached response exists, it is returned immediately
        without making an API call, saving tokens and latency.
        
        On cache miss, retries up to self.llm_max_retries times with exponential
        backoff when encountering transient/retryable exceptions (network errors,
        timeouts, rate limits). Successful responses are stored in the cache.
        
        Args:
            messages: The message list to send to the LLM.
            purpose: A human-readable description of the call purpose for logging.
            
        Returns:
            The LLM response string.
            
        Raises:
            LLMCallError: After all retry attempts are exhausted for retryable errors.
            Exception: Immediately for non-retryable errors.
        """
        # Check cache first
        cache_key = None
        if self._llm_cache_enabled:
            cache_key = _compute_cache_key(messages)
            cached_response = self._llm_cache.get(cache_key)
            if cached_response is not None:
                logger.debug(
                    "LLM cache hit for '%s' (key=%s...)", purpose, cache_key[:12]
                )
                self._notify(f"  [cache-hit] Using cached LLM response for {purpose}")
                return cached_response
        
        last_exception: Optional[BaseException] = None
        backoff = self.llm_initial_backoff
        
        for attempt in range(1, self.llm_max_retries + 1):
            try:
                response = self.llm.chat(messages)
                
                # Store successful response in cache
                if self._llm_cache_enabled and cache_key is not None:
                    self._llm_cache.put(cache_key, response)
                    logger.debug(
                        "LLM response cached for '%s' (key=%s...)",
                        purpose, cache_key[:12]
                    )
                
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

    def _invoke_tool_call_with_retry(
        self,
        tool_name: str,
        tool_func: Callable,
        tool_args: dict,
        timeout: float,
    ) -> Any:
        """Invoke a single tool call wrapped in a retry loop with exponential backoff and jitter.

        Catches transient exceptions (TimeoutError, ConnectionError, OSError) and retries
        up to ``self.tool_call_max_retries`` times.  Permanent exceptions (ValueError,
        TypeError, KeyError) are re-raised immediately without retry.  Every retry attempt
        is logged with full exception details so failures are observable.

        Args:
            tool_name: Name of the tool (used for logging).
            tool_func: The callable to invoke.
            tool_args: Keyword arguments to pass to the callable.
            timeout: Timeout in seconds for each individual attempt.

        Returns:
            The result of the tool call on success.

        Raises:
            The original exception if it is permanent or if all retry attempts are exhausted.
        """
        max_attempts = self.tool_call_max_retries
        last_exception: Optional[BaseException] = None

        for attempt in range(1, max_attempts + 1):
            try:
                result = self._execute_with_timeout(tool_func, timeout, **tool_args)
                return result
            except PERMANENT_EXCEPTIONS as exc:
                # Permanent errors — log and re-raise immediately, no retry
                logger.error(
                    "Tool '%s' call attempt %d/%d hit permanent error [%s]: %s — not retrying",
                    tool_name,
                    attempt,
                    max_attempts,
                    type(exc).__name__,
                    exc,
                )
                raise
            except TRANSIENT_EXCEPTIONS as exc:
                last_exception = exc
                if attempt < max_attempts:
                    backoff = _compute_backoff_with_jitter(
                        self.tool_call_initial_backoff,
                        attempt - 1,
                        self.tool_call_backoff_multiplier,
                    )
                    logger.warning(
                        "Tool '%s' call attempt %d/%d failed with transient error "
                        "[%s]: %s. Retrying in %.2fs…",
                        tool_name,
                        attempt,
                        max_attempts,
                        type(exc).__name__,
                        exc,
                        backoff,
                    )
                    self._notify(
                        f"  [tool-retry] Tool '{tool_name}' attempt {attempt}/{max_attempts} "
                        f"failed with {type(exc).__name__}: {str(exc)[:120]}. "
                        f"Retrying in {backoff:.2f}s…"
                    )
                    time.sleep(backoff)
                else:
                    logger.error(
                        "Tool '%s' call exhausted all %d attempts. "
                        "Last transient error [%s]: %s",
                        tool_name,
                        max_attempts,
                        type(exc).__name__,
                        exc,
                    )
                    raise
            except Exception as exc:
                # Unknown / uncategorised exception — do NOT retry, re-raise
                logger.error(
                    "Tool '%s' call attempt %d/%d hit unexpected error [%s]: %s — not retrying",
                    tool_name,
                    attempt,
                    max_attempts,
                    type(exc).__name__,
                    exc,
                )
                raise

        # Safety net (should not be reached)
        if last_exception is not None:
            raise last_exception
        raise RuntimeError(f"Unexpected exit from retry loop for tool '{tool_name}'")

    def _execute_tool_with_retry(
        self,
        tool_name: str,
        tool_args: dict,
        tool_func: Any = None,
        timeout: Optional[float] = None,
    ) -> Any:
        """Execute a tool invocation with classified retry logic.
        
        If tool_func is not provided, it will be resolved from the registry.
        
        Transient errors (TimeoutError, ConnectionError, OSError with errno) are
        retried up to max_retries times with exponential backoff (1s, 2s, 4s).
        
        Permanent errors (KeyError, ValueError, TypeError) fail immediately with
        enriched error messages including exception type, tool name, and sanitized args.
        
        Returns:
            The tool result on success.
            
        Raises:
            ToolExecutionError: On permanent failure or exhausted retries.
        """
        # Resolve the tool function if not provided
        if tool_func is None:
            tool_func = self._resolve_tool(tool_name)
            if tool_func is None:
                available = [e.name for e in self._registry.list_tools()]
                raise ToolExecutionError(
                    category="permanent",
                    exception_type="ToolNotFoundError",
                    tool_name=tool_name,
                    message=(
                        f"Tool '{tool_name}' is not registered. "
                        f"Available tools: {available}"
                    ),
                    retry_count=0,
                    recovery_hint=(
                        f"Tool '{tool_name}' was not found in the registry. "
                        f"Register it first using registry.register() or check "
                        f"the tool name for typos. Available: {available}"
                    ),
                    sanitized_args=_sanitize_args(tool_args),
                )

        # Resolve timeout: check registry entry first, then tool_timeouts config
        if timeout is None:
            entry = self._registry.get_tool(tool_name)
            if entry is not None and entry.timeout is not None:
                timeout = entry.timeout

        backoff = self.initial_backoff
        last_error: Optional[BaseException] = None
        retries_attempted = 0
        effective_timeout = timeout or self._get_tool_timeout(tool_name)
        sanitized = _sanitize_args(tool_args)
        
        for attempt in range(self.max_retries):
            try:
                # Use the inner per-call retry wrapper which handles transient
                # retries with jitter for each individual invocation attempt.
                result = self._invoke_tool_call_with_retry(
                    tool_name, tool_func, tool_args, effective_timeout
                )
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
        """Get the configured timeout for a tool.
        
        Checks the registry entry first for a tool-specific timeout,
        then falls back to the tool_timeouts config dict, then to the default.
        """
        # Check registry entry for timeout override
        entry = self._registry.get_tool(tool_name)
        if entry is not None and entry.timeout is not None:
            return entry.timeout
        # Fall back to configured timeouts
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