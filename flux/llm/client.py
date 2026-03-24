"""LLM abstraction layer — wraps Claude as Flux's neural backbone."""

from __future__ import annotations

import json
import os
import time
import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import anthropic
from anthropic import APIError, APITimeoutError, RateLimitError


@dataclass
class Message:
    role: str  # "user" | "assistant"
    content: str


@dataclass
class LLMResponse:
    content: str
    input_tokens: int
    output_tokens: int
    stop_reason: str | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


class CircuitState(Enum):
    CLOSED = "closed"        # Normal operation — requests pass through
    OPEN = "open"            # Tripped — requests are immediately rejected
    HALF_OPEN = "half_open"  # Testing — one request allowed to probe recovery


class CircuitBreakerError(Exception):
    """Raised when the circuit breaker is open and blocking calls."""
    pass


class CircuitBreaker:
    """Tracks consecutive LLM call failures and trips open after a threshold.

    States:
        CLOSED   — Normal. Requests flow through. Failures are counted.
        OPEN     — Tripped after `failure_threshold` consecutive failures.
                   All calls immediately raise CircuitBreakerError.
        HALF_OPEN — After `cooldown_seconds`, one probe request is allowed.
                    If it succeeds the circuit closes; if it fails it re-opens.
    """

    def __init__(
        self,
        failure_threshold: int = 5,
        cooldown_seconds: float = 60.0,
    ):
        self.failure_threshold = failure_threshold
        self.cooldown_seconds = cooldown_seconds

        self._state = CircuitState.CLOSED
        self._consecutive_failures = 0
        self._last_failure_time: float | None = None
        self._lock = threading.Lock()

    @property
    def state(self) -> CircuitState:
        """Return the current effective state, accounting for cooldown expiry."""
        with self._lock:
            return self._effective_state()

    def _effective_state(self) -> CircuitState:
        """Must be called while holding self._lock."""
        if self._state == CircuitState.OPEN and self._last_failure_time is not None:
            elapsed = time.monotonic() - self._last_failure_time
            if elapsed >= self.cooldown_seconds:
                self._state = CircuitState.HALF_OPEN
        return self._state

    @property
    def consecutive_failures(self) -> int:
        with self._lock:
            return self._consecutive_failures

    # ------------------------------------------------------------------
    # Public API used by FluxLLM
    # ------------------------------------------------------------------

    def pre_call(self) -> None:
        """Check whether the call is allowed. Raises CircuitBreakerError if not."""
        with self._lock:
            state = self._effective_state()
            if state == CircuitState.OPEN:
                remaining = 0.0
                if self._last_failure_time is not None:
                    remaining = max(
                        0.0,
                        self.cooldown_seconds - (time.monotonic() - self._last_failure_time),
                    )
                raise CircuitBreakerError(
                    f"Circuit breaker is OPEN after {self._consecutive_failures} "
                    f"consecutive failures. Retry in {remaining:.1f}s."
                )
            # CLOSED and HALF_OPEN both allow the call to proceed

    def record_success(self) -> None:
        """Record a successful call — resets the breaker to CLOSED."""
        with self._lock:
            self._consecutive_failures = 0
            self._state = CircuitState.CLOSED

    def record_failure(self) -> None:
        """Record a failed call — may trip the breaker to OPEN."""
        with self._lock:
            self._consecutive_failures += 1
            self._last_failure_time = time.monotonic()
            if self._consecutive_failures >= self.failure_threshold:
                self._state = CircuitState.OPEN
            # If we were HALF_OPEN and the probe failed, re-open
            if self._state == CircuitState.HALF_OPEN:
                self._state = CircuitState.OPEN

    def reset(self) -> None:
        """Manually reset the circuit breaker to CLOSED."""
        with self._lock:
            self._consecutive_failures = 0
            self._state = CircuitState.CLOSED
            self._last_failure_time = None


class FluxLLM:
    """Neural backbone for Flux — all LLM calls go through here."""

    def __init__(
        self,
        model: str = "claude-sonnet-4-20250514",
        max_tokens: int = 4096,
        temperature: float = 0.7,
        max_retries: int = 5,
        initial_retry_delay: float = 1.0,
        max_retry_delay: float = 60.0,
        circuit_failure_threshold: int = 5,
        circuit_cooldown_seconds: float = 60.0,
    ):
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY environment variable is required. "
                "Get one at https://console.anthropic.com/"
            )
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.max_retries = max_retries
        self.initial_retry_delay = initial_retry_delay
        self.max_retry_delay = max_retry_delay
        self._total_input_tokens = 0
        self._total_output_tokens = 0

        # Circuit breaker protects against cascading failures
        self.circuit_breaker = CircuitBreaker(
            failure_threshold=circuit_failure_threshold,
            cooldown_seconds=circuit_cooldown_seconds,
        )

    def _retry_with_backoff(self, func, *args, **kwargs):
        """Execute a function with exponential backoff retry logic."""
        last_exception = None
        delay = self.initial_retry_delay

        for attempt in range(self.max_retries):
            try:
                return func(*args, **kwargs)
            except RateLimitError as e:
                last_exception = e
                if attempt < self.max_retries - 1:
                    # Use retry-after header if available, otherwise exponential backoff
                    retry_after = getattr(e.response.headers, 'retry-after', None)
                    if retry_after:
                        sleep_time = float(retry_after)
                    else:
                        sleep_time = min(delay, self.max_retry_delay)
                    print(f"Rate limit hit. Retrying in {sleep_time:.1f}s... (attempt {attempt + 1}/{self.max_retries})")
                    time.sleep(sleep_time)
                    delay *= 2  # Exponential backoff
            except (APITimeoutError, APIError) as e:
                last_exception = e
                if attempt < self.max_retries - 1:
                    sleep_time = min(delay, self.max_retry_delay)
                    error_type = type(e).__name__
                    print(f"{error_type} occurred. Retrying in {sleep_time:.1f}s... (attempt {attempt + 1}/{self.max_retries})")
                    time.sleep(sleep_time)
                    delay *= 2  # Exponential backoff
            except Exception as e:
                # For unexpected errors, don't retry
                raise e

        # If we've exhausted all retries, raise the last exception
        if last_exception:
            raise last_exception

    def think(
        self,
        prompt: str,
        *,
        system: str | None = None,
        history: list[Message] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        tools: list[dict] | None = None,
    ) -> LLMResponse:
        """Core method — send a thought to the neural backbone and get a response."""
        # Check circuit breaker before attempting the call
        self.circuit_breaker.pre_call()

        messages = []
        if history:
            for msg in history:
                messages.append({"role": msg.role, "content": msg.content})
        messages.append({"role": "user", "content": prompt})

        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens or self.max_tokens,
            "temperature": temperature if temperature is not None else self.temperature,
            "messages": messages,
        }
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = tools

        try:
            response = self._retry_with_backoff(self.client.messages.create, **kwargs)
        except Exception:
            # All retries exhausted — record failure in circuit breaker then re-raise
            self.circuit_breaker.record_failure()
            raise

        # Successful API call — record success to reset the breaker
        self.circuit_breaker.record_success()

        # Extract content
        text_content = ""
        tool_calls = []
        for block in response.content:
            if block.type == "text":
                text_content += block.text
            elif block.type == "tool_use":
                tool_calls.append(
                    {"id": block.id, "name": block.name, "input": block.input}
                )

        self._total_input_tokens += response.usage.input_tokens
        self._total_output_tokens += response.usage.output_tokens

        return LLMResponse(
            content=text_content,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            stop_reason=response.stop_reason,
            tool_calls=tool_calls,
        )

    def extract_json(self, prompt: str, *, system: str | None = None) -> Any:
        """Ask the LLM to return structured JSON."""
        full_prompt = (
            f"{prompt}\n\n"
            "Respond ONLY with valid JSON. No markdown, no explanation, just JSON."
        )
        response = self.think(full_prompt, system=system, temperature=0.2)
        text = response.content.strip()
        # Strip markdown code fences if present
        if text.startswith("```"):
            text = text.split("\n", 1)[1] if "\n" in text else text[3:]
            if text.endswith("```"):
                text = text[:-3]
            text = text.strip()
        return json.loads(text)

    def evaluate(
        self,
        content: str,
        rubric: dict[str, str],
        context: str = "",
    ) -> dict[str, Any]:
        """Evaluate content against a structured rubric — used by meta-cognition."""
        rubric_text = "\n".join(f"- **{k}**: {v}" for k, v in rubric.items())
        prompt = (
            f"Evaluate the following content against this rubric.\n\n"
            f"## Content\n{content}\n\n"
            f"## Context\n{context}\n\n"
            f"## Rubric\n{rubric_text}\n\n"
            f"For each rubric dimension, provide a score (1-10) and brief explanation.\n"
            f"Also provide an overall confidence: high, medium, low, or critical_failure.\n"
            f"Also identify the primary failure_mode if any."
        )
        return self.extract_json(prompt, system="You are a rigorous evaluator.")

    def summarize(self, content: str, *, max_length: int = 200) -> str:
        """Compress content into a summary."""
        response = self.think(
            f"Summarize this in {max_length} characters or less. "
            f"Be extremely concise:\n\n{content}",
            temperature=0.3,
        )
        return response.content.strip()

    @property
    def token_usage(self) -> dict[str, int]:
        return {
            "total_input": self._total_input_tokens,
            "total_output": self._total_output_tokens,
            "total": self._total_input_tokens + self._total_output_tokens,
        }