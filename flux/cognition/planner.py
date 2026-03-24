"""Planner — decomposes goals into executable plans.

The planner is the 'prefrontal cortex' of Flux: it takes a high-level
goal and breaks it into concrete, ordered steps.
"""

from __future__ import annotations

import functools
import json
import logging
import re
from typing import Any

from flux.llm.client import FluxLLM
from flux.memory.working import WorkingMemory

logger = logging.getLogger(__name__)

_PLANNER_SYSTEM_BASE = """You are the planning module of Flux, an autonomous AGI on macOS.
Decompose the goal into concrete steps that USE REAL TOOLS.

CRITICAL RULES:
1. Each step = one tool call. Be specific: "Use file_write to create /path/to/file.html with the chat UI"
2. ALWAYS include the tool name in the step description
3. If creating a file, ALWAYS add a step to open it: "Use open_file to open /path/to/file.html"
4. If creating a web app, add steps to: write file -> start server -> open in browser
5. Keep plans to 2-5 steps. No fluff.
6. Steps execute SEQUENTIALLY — each one calls a REAL tool.
7. The user speaks Spanish. Respond in Spanish if generating user-facing text.
8. Each step MUST include a 'depends_on' field: a list of zero-based indices of prerequisite steps that must complete before this step runs. Use an empty list [] if the step has no prerequisites.
9. Each step MUST include a 'verify' field: a short string describing how to confirm the step succeeded (e.g., "Check that /path/to/file.html exists and is non-empty").

Available tools: file_write, file_read, file_list, code_execute, shell,
web_search, web_fetch, open_url, open_file, open_app, say, notify,
applescript, clipboard_copy, clipboard_paste, system_info, list_running_apps

Return ONLY a JSON array of step objects. Each object must have exactly three keys:
  - "step": string describing the action (include the tool name)
  - "depends_on": list of integer indices of prerequisite steps (0-based), or [] if none
  - "verify": string describing how to confirm success

Example:
[
  {"step": "Use file_write to create /tmp/hello.html with a greeting page", "depends_on": [], "verify": "Check that /tmp/hello.html exists and contains HTML content"},
  {"step": "Use open_file to open /tmp/hello.html in the browser", "depends_on": [0], "verify": "Confirm the browser opened the file without errors"}
]

No markdown. No explanation. Just the JSON array."""


@functools.lru_cache(maxsize=32)
def _build_system_prompt(tools_key: tuple[str, ...] | None) -> str:
    """Build and cache the system prompt for a given set of available tools.

    Parameters
    ----------
    tools_key:
        A *tuple* of tool names (hashable so it works as an lru_cache key),
        or ``None`` to use the default tool list baked into the base prompt.
    """
    if tools_key is None:
        return _PLANNER_SYSTEM_BASE

    tools_csv = ", ".join(tools_key)
    # Replace the hard-coded tool list with the caller-supplied one.
    base = _PLANNER_SYSTEM_BASE
    # Find the "Available tools: …" line and replace it.
    marker = "Available tools: "
    idx = base.find(marker)
    if idx == -1:
        # Marker not found — just append
        return base + f"\n\nAvailable tools: {tools_csv}"

    # Everything before the marker + new tool list + everything after the
    # original line (which ends at the next newline).
    before = base[:idx + len(marker)]
    after_newline = base.find("\n", idx)
    after = base[after_newline:] if after_newline != -1 else ""
    return before + tools_csv + after


# Keep the old module-level name around for any external consumers.
PLANNER_SYSTEM = _PLANNER_SYSTEM_BASE


def _try_extract_json_with_regex(text: str) -> list[dict[str, Any]] | None:
    """Attempt to extract a JSON array from raw text using regex fallbacks.

    This handles cases where the LLM wraps JSON in markdown fences or
    includes extra text around the JSON array.

    Returns the parsed list if successful, or None.
    """
    if not isinstance(text, str):
        return None

    # Try to find a JSON array in the text
    # Pattern 1: markdown code fences
    fence_match = re.search(r'```(?:json)?\s*(\[.*?\])\s*```', text, re.DOTALL)
    if fence_match:
        try:
            result = json.loads(fence_match.group(1))
            if isinstance(result, list):
                return result
        except (json.JSONDecodeError, ValueError):
            pass

    # Pattern 2: find the outermost [ ... ] in the text
    bracket_match = re.search(r'\[.*\]', text, re.DOTALL)
    if bracket_match:
        try:
            result = json.loads(bracket_match.group(0))
            if isinstance(result, list):
                return result
        except (json.JSONDecodeError, ValueError):
            pass

    # Pattern 3: extract individual step descriptions using regex
    # Look for patterns like "step": "..." or numbered steps
    step_patterns = re.findall(
        r'"step"\s*:\s*"([^"]+)"', text
    )
    if step_patterns:
        return [
            {
                "step": s,
                "depends_on": [i - 1] if i > 0 else [],
                "verify": "Check that the action completed without errors",
            }
            for i, s in enumerate(step_patterns)
        ]

    # Pattern 4: numbered list items (e.g., "1. Use file_write to ...")
    numbered_steps = re.findall(
        r'^\s*\d+\.\s*(.+)$', text, re.MULTILINE
    )
    if numbered_steps:
        return [
            {
                "step": s.strip(),
                "depends_on": [i - 1] if i > 0 else [],
                "verify": "Check that the action completed without errors",
            }
            for i, s in enumerate(numbered_steps)
        ]

    # Pattern 5: bullet list items
    bullet_steps = re.findall(
        r'^\s*[-*]\s+(.+)$', text, re.MULTILINE
    )
    if bullet_steps:
        return [
            {
                "step": s.strip(),
                "depends_on": [i - 1] if i > 0 else [],
                "verify": "Check that the action completed without errors",
            }
            for i, s in enumerate(bullet_steps)
        ]

    return None


def _make_fallback_plan(
    goal: str,
    error_note: str = "",
) -> list[dict[str, Any]]:
    """Create a single-step fallback plan when parsing fails.

    Parameters
    ----------
    goal:
        The original goal text.
    error_note:
        Optional note about what went wrong during parsing.

    Returns
    -------
    list[dict[str, Any]]
        A single-step plan list.
    """
    description = f"Directly attempt: {goal}"
    if error_note:
        description += f" [Plan parse error: {error_note}]"
    return [
        {
            "step": description,
            "depends_on": [],
            "verify": "Check that the goal was achieved",
        }
    ]


def _parse_plan_steps(raw: Any) -> list[dict[str, Any]]:
    """Parse and validate plan steps from LLM output.

    Accepts either:
    - A list of dicts with 'step', 'depends_on', 'verify' keys
    - A list of plain strings (legacy format, auto-upgraded)

    Returns a list of validated step dicts. Each dict has:
    - 'step' (str): the action description
    - 'depends_on' (list[int]): prerequisite step indices
    - 'verify' (str): how to confirm success
    """
    if not isinstance(raw, list):
        raise ValueError(f"Expected a list, got {type(raw).__name__}")

    steps: list[dict[str, Any]] = []
    num_steps = len(raw)

    for i, item in enumerate(raw):
        if isinstance(item, str):
            # Legacy format: plain string, auto-upgrade
            steps.append({
                "step": item,
                "depends_on": [i - 1] if i > 0 else [],
                "verify": "Check that the action completed without errors",
            })
        elif isinstance(item, dict):
            # New structured format
            step_text = item.get("step")
            if not isinstance(step_text, str) or not step_text.strip():
                raise ValueError(
                    f"Step {i}: 'step' field must be a non-empty string, "
                    f"got {step_text!r}"
                )

            # Parse depends_on
            depends_on = item.get("depends_on", [])
            if depends_on is None:
                depends_on = []
            if not isinstance(depends_on, list):
                raise ValueError(
                    f"Step {i}: 'depends_on' must be a list, "
                    f"got {type(depends_on).__name__}"
                )
            # Validate each dependency index
            validated_deps: list[int] = []
            for dep in depends_on:
                if not isinstance(dep, (int, float)):
                    raise ValueError(
                        f"Step {i}: dependency {dep!r} is not an integer"
                    )
                dep_int = int(dep)
                if dep_int < 0 or dep_int >= num_steps:
                    raise ValueError(
                        f"Step {i}: dependency index {dep_int} out of range "
                        f"[0, {num_steps - 1}]"
                    )
                if dep_int == i:
                    raise ValueError(
                        f"Step {i}: step cannot depend on itself"
                    )
                if dep_int >= i:
                    raise ValueError(
                        f"Step {i}: forward dependency on step {dep_int} "
                        f"is not allowed"
                    )
                validated_deps.append(dep_int)

            # Parse verify
            verify = item.get("verify", "")
            if not isinstance(verify, str) or not verify.strip():
                verify = "Check that the action completed without errors"

            steps.append({
                "step": step_text.strip(),
                "depends_on": validated_deps,
                "verify": verify.strip(),
            })
        else:
            raise ValueError(
                f"Step {i}: expected a string or dict, got {type(item).__name__}"
            )

    return steps


def _steps_to_strings(parsed_steps: list[dict[str, Any]]) -> list[str]:
    """Convert parsed step dicts back to plain strings for backward compat.

    The structured metadata is preserved in the step string as a suffix
    that the executor can parse if needed.
    """
    return [s["step"] for s in parsed_steps]


class PlanStep:
    """Represents a single step in a plan with metadata."""

    __slots__ = ("description", "depends_on", "verify", "index")

    def __init__(
        self,
        description: str,
        depends_on: list[int] | None = None,
        verify: str = "",
        index: int = 0,
    ):
        self.description = description
        self.depends_on = depends_on or []
        self.verify = verify
        self.index = index

    def __str__(self) -> str:
        return self.description

    def __repr__(self) -> str:
        return (
            f"PlanStep(index={self.index}, description={self.description!r}, "
            f"depends_on={self.depends_on}, verify={self.verify!r})"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.description,
            "depends_on": self.depends_on,
            "verify": self.verify,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], index: int = 0) -> PlanStep:
        return cls(
            description=data["step"],
            depends_on=data.get("depends_on", []),
            verify=data.get("verify", ""),
            index=index,
        )


def _safe_parse_llm_plan(
    raw: Any,
    goal: str,
    raw_text: str | None = None,
) -> list[dict[str, Any]]:
    """Safely parse LLM plan output with multiple fallback strategies.

    Parameters
    ----------
    raw:
        The parsed JSON output from the LLM (may be None if parsing failed).
    goal:
        The original goal, used for fallback plan generation.
    raw_text:
        The raw text response from the LLM, used for regex fallback extraction.

    Returns
    -------
    list[dict[str, Any]]
        A list of step dicts, guaranteed to be non-empty.
    """
    # Strategy 1: Try normal parsing of the already-parsed JSON
    if raw is not None:
        try:
            return _parse_plan_steps(raw)
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            logger.warning(
                "Plan step validation failed: %s. Attempting regex fallback.",
                exc,
            )

    # Strategy 2: If we have raw text, try regex extraction
    if raw_text:
        try:
            regex_result = _try_extract_json_with_regex(raw_text)
            if regex_result:
                parsed = _parse_plan_steps(regex_result)
                if parsed:
                    logger.info(
                        "Successfully extracted %d plan steps via regex fallback.",
                        len(parsed),
                    )
                    return parsed
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            logger.warning(
                "Regex fallback parsing also failed: %s. Using fallback plan.",
                exc,
            )

    # Strategy 3: If raw is a list, try to salvage individual items
    if isinstance(raw, list) and raw:
        salvaged: list[dict[str, Any]] = []
        for i, item in enumerate(raw):
            try:
                if isinstance(item, str) and item.strip():
                    salvaged.append({
                        "step": item.strip(),
                        "depends_on": [i - 1] if i > 0 else [],
                        "verify": "Check that the action completed without errors",
                    })
                elif isinstance(item, dict) and item.get("step"):
                    step_text = str(item["step"]).strip()
                    if step_text:
                        deps = item.get("depends_on", [])
                        if not isinstance(deps, list):
                            deps = [i - 1] if i > 0 else []
                        # Clamp deps to valid range
                        valid_deps = [
                            d for d in deps
                            if isinstance(d, (int, float))
                            and 0 <= int(d) < i
                        ]
                        verify = item.get("verify", "")
                        if not isinstance(verify, str) or not verify.strip():
                            verify = "Check that the action completed without errors"
                        salvaged.append({
                            "step": step_text,
                            "depends_on": [int(d) for d in valid_deps],
                            "verify": verify.strip(),
                        })
            except Exception:
                continue

        if salvaged:
            logger.info(
                "Salvaged %d of %d plan steps from partially valid response.",
                len(salvaged),
                len(raw),
            )
            return salvaged

    # Strategy 4: Single-step fallback
    logger.warning(
        "All plan parsing strategies failed for goal: %.100s. "
        "Returning single-step fallback plan.",
        goal,
    )
    return _make_fallback_plan(goal, error_note="LLM response could not be parsed")


class Planner:
    """Generates and revises plans for achieving goals."""

    def __init__(self, llm: FluxLLM):
        self.llm = llm

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _system_prompt(available_tools: list[str] | None) -> str:
        """Return a (cached) system prompt appropriate for *available_tools*."""
        tools_key: tuple[str, ...] | None = None
        if available_tools:
            tools_key = tuple(available_tools)
        return _build_system_prompt(tools_key)

    def _call_llm_for_plan(
        self,
        prompt: str,
        system: str,
        goal: str,
    ) -> list[dict[str, Any]]:
        """Call the LLM and safely parse the plan response.

        Wraps JSON parsing in try/except with regex fallbacks and
        returns a guaranteed non-empty list of step dicts.
        """
        raw = None
        raw_text = None

        try:
            raw = self.llm.extract_json(prompt, system=system)
        except json.JSONDecodeError as exc:
            logger.warning(
                "JSONDecodeError when parsing LLM plan response: %s", exc
            )
            # Try to get the raw text for regex fallback
            try:
                raw_text = self.llm.chat(prompt, system=system)
            except Exception as inner_exc:
                logger.warning(
                    "Failed to get raw text from LLM for regex fallback: %s",
                    inner_exc,
                )
        except (TypeError, ValueError) as exc:
            logger.warning(
                "Type/Value error when parsing LLM plan response: %s", exc
            )
            try:
                raw_text = self.llm.chat(prompt, system=system)
            except Exception as inner_exc:
                logger.warning(
                    "Failed to get raw text from LLM for regex fallback: %s",
                    inner_exc,
                )
        except Exception as exc:
            logger.warning(
                "Unexpected error when calling LLM for plan: %s (%s)",
                exc,
                type(exc).__name__,
            )

        return _safe_parse_llm_plan(raw, goal, raw_text)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def create_plan(
        self,
        goal: str,
        context: str = "",
        available_tools: list[str] | None = None,
    ) -> list[str]:
        """Generate a plan for achieving a goal.

        Returns a list of step description strings for backward compatibility.
        Use :meth:`create_structured_plan` to get full :class:`PlanStep` objects.
        """
        steps = self.create_structured_plan(goal, context, available_tools)
        return [s.description for s in steps]

    def create_structured_plan(
        self,
        goal: str,
        context: str = "",
        available_tools: list[str] | None = None,
    ) -> list[PlanStep]:
        """Generate a structured plan with dependency and verification info."""
        system = self._system_prompt(available_tools)

        tools_info = ""
        if available_tools:
            tools_info = f"\nAvailable tools: {', '.join(available_tools)}"

        prompt = (
            f"Create a plan to achieve this goal:\n\n"
            f"## Goal\n{goal}\n"
            f"{tools_info}\n"
        )
        if context:
            prompt += f"\n## Context\n{context}\n"

        prompt += (
            "\nReturn a JSON array of step objects, each with 'step', "
            "'depends_on', and 'verify' fields."
        )

        try:
            parsed = self._call_llm_for_plan(prompt, system, goal)
            return [
                PlanStep.from_dict(s, index=i) for i, s in enumerate(parsed)
            ]
        except Exception as exc:
            # Ultimate safety net: should never reach here given
            # _call_llm_for_plan's guarantees, but just in case.
            logger.error(
                "Unexpected error in create_structured_plan: %s (%s). "
                "Returning single-step fallback.",
                exc,
                type(exc).__name__,
            )
            return [
                PlanStep(
                    description=f"Directly attempt: {goal} [Plan creation error: {exc}]",
                    depends_on=[],
                    verify="Check that the goal was achieved",
                    index=0,
                )
            ]

    def revise_plan(
        self,
        working_memory: WorkingMemory,
        failure_reason: str = "",
    ) -> list[str]:
        """Revise the remaining plan based on what happened so far.

        Returns a list of step description strings for backward compatibility.
        Use :meth:`revise_structured_plan` to get full :class:`PlanStep` objects.
        """
        steps = self.revise_structured_plan(working_memory, failure_reason)
        return [s.description for s in steps]

    def revise_structured_plan(
        self,
        working_memory: WorkingMemory,
        failure_reason: str = "",
    ) -> list[PlanStep]:
        """Revise the remaining plan, returning structured PlanStep objects."""
        system = self._system_prompt(None)

        completed = working_memory.plan[:working_memory.current_step]
        remaining = working_memory.plan[working_memory.current_step:]

        prompt = (
            f"The current plan needs revision.\n\n"
            f"## Goal\n{working_memory.goal}\n\n"
            f"## Completed Steps\n"
            + "\n".join(f"- [done] {s}" for s in completed)
            + f"\n\n## Remaining Steps\n"
            + "\n".join(f"- {s}" for s in remaining)
        )
        if failure_reason:
            prompt += f"\n\n## Problem\n{failure_reason}"
        if working_memory.strategy != "default":
            prompt += f"\n\n## Strategy Hint\n{working_memory.strategy}"

        prompt += (
            "\n\nRevise the remaining steps. Return a JSON array of "
            "step objects (each with 'step', 'depends_on', 'verify') "
            "for the NEW remaining steps (not the completed ones). "
            "Note: depends_on indices are relative to the NEW array (0-based)."
        )

        try:
            parsed = self._call_llm_for_plan(
                prompt, system, working_memory.goal
            )

            # Rebuild full plan: completed (as plain steps) + new structured steps
            completed_steps = [
                PlanStep(
                    description=s,
                    depends_on=[i - 1] if i > 0 else [],
                    verify="Already completed",
                    index=i,
                )
                for i, s in enumerate(completed)
            ]
            offset = len(completed)
            new_steps = [
                PlanStep(
                    description=s["step"],
                    depends_on=[d + offset for d in s.get("depends_on", [])],
                    verify=s.get("verify", "Check that the action completed without errors"),
                    index=i + offset,
                )
                for i, s in enumerate(parsed)
            ]
            return completed_steps + new_steps
        except Exception as exc:
            logger.error(
                "Unexpected error in revise_structured_plan: %s (%s). "
                "Keeping original plan.",
                exc,
                type(exc).__name__,
            )

        # Keep original if revision fails — convert to PlanStep objects
        return [
            PlanStep(
                description=s,
                depends_on=[i - 1] if i > 0 else [],
                verify="Check that the action completed without errors",
                index=i,
            )
            for i, s in enumerate(working_memory.plan)
        ]

    def should_replan(self, working_memory: WorkingMemory) -> bool:
        """Decide if the plan needs revision."""
        # Replan if confidence is low or we've retried too much
        if working_memory.confidence < 0.4:
            return True
        if working_memory.retries >= 2:
            return True
        return False

    @staticmethod
    def check_preconditions(
        step: PlanStep,
        completed_indices: set[int],
    ) -> tuple[bool, list[int]]:
        """Check whether all prerequisites for a step have been completed.

        Parameters
        ----------
        step:
            The step to check.
        completed_indices:
            Set of step indices that have been successfully completed.

        Returns
        -------
        tuple[bool, list[int]]
            A tuple of (all_met, missing) where *all_met* is True if every
            dependency is satisfied, and *missing* lists the indices that
            are not yet completed.
        """
        missing = [d for d in step.depends_on if d not in completed_indices]
        return (len(missing) == 0, missing)