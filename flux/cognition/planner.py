"""Planner — decomposes goals into executable plans.

The planner is the 'prefrontal cortex' of Flux: it takes a high-level
goal and breaks it into concrete, ordered steps.

Uses a two-phase planning approach:
1. Chain-of-thought analysis: identify dependencies, failure points,
   resource requirements, and ordering constraints.
2. Concrete plan generation: use the analysis as context to produce
   the step-by-step plan.
"""

from __future__ import annotations

import functools
import json
import logging
import re
from collections import deque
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

_COT_ANALYSIS_SYSTEM = """You are the analytical reasoning module of Flux, an autonomous AGI on macOS.
Your job is to think deeply about a goal BEFORE creating a plan. You do NOT create the plan itself.

Analyze the goal and produce a structured chain-of-thought covering:

1. **Goal Decomposition**: Break down what the goal actually requires. What are the sub-tasks?
2. **Dependencies**: What depends on what? What must happen before other things can happen?
3. **Resource Requirements**: What files, tools, APIs, or system resources are needed?
4. **Potential Failure Points**: What could go wrong at each stage? What are the risks?
5. **Ordering Constraints**: What is the optimal order of operations and why?
6. **Tool Selection**: Which specific tools from the available set are best suited for each sub-task?
7. **Verification Strategy**: How can we confirm each sub-task succeeded?

Available tools: file_write, file_read, file_list, code_execute, shell,
web_search, web_fetch, open_url, open_file, open_app, say, notify,
applescript, clipboard_copy, clipboard_paste, system_info, list_running_apps

Be thorough but concise. Focus on actionable insights that will help create a better plan.
Write your analysis as plain text (no JSON). This analysis will be fed into the planning phase."""


class PlanDependencyError(Exception):
    """Raised when plan step dependencies contain cycles or unreachable nodes."""

    def __init__(self, message: str, offending_steps: list[int] | None = None):
        self.offending_steps = offending_steps or []
        super().__init__(message)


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


@functools.lru_cache(maxsize=32)
def _build_cot_system_prompt(tools_key: tuple[str, ...] | None) -> str:
    """Build and cache the chain-of-thought system prompt for a given set of tools."""
    if tools_key is None:
        return _COT_ANALYSIS_SYSTEM

    tools_csv = ", ".join(tools_key)
    base = _COT_ANALYSIS_SYSTEM
    marker = "Available tools: "
    idx = base.find(marker)
    if idx == -1:
        return base + f"\n\nAvailable tools: {tools_csv}"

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


def _validate_dependency_graph(steps: list[dict[str, Any]]) -> None:
    """Run a topological sort over step dependencies to detect cycles and unreachable nodes.

    Parameters
    ----------
    steps:
        A list of step dicts, each containing at least a ``depends_on`` key
        with a list of integer prerequisite indices.

    Raises
    ------
    PlanDependencyError
        If the dependency graph contains a cycle or if any steps would be
        unreachable (i.e., depend on steps involved in a cycle).
    """
    n = len(steps)
    if n == 0:
        return

    # Build adjacency list and in-degree counts.
    # Edge: dependency -> step  (dep must complete before step can run)
    adj: list[list[int]] = [[] for _ in range(n)]
    in_degree = [0] * n

    for i, step in enumerate(steps):
        deps = step.get("depends_on", [])
        if not isinstance(deps, list):
            deps = []
        for dep in deps:
            if isinstance(dep, (int, float)):
                dep_int = int(dep)
                if 0 <= dep_int < n and dep_int != i:
                    adj[dep_int].append(i)
                    in_degree[i] += 1

    # Kahn's algorithm for topological sort
    queue: deque[int] = deque()
    for i in range(n):
        if in_degree[i] == 0:
            queue.append(i)

    sorted_count = 0
    while queue:
        node = queue.popleft()
        sorted_count += 1
        for neighbor in adj[node]:
            in_degree[neighbor] -= 1
            if in_degree[neighbor] == 0:
                queue.append(neighbor)

    if sorted_count == n:
        # All nodes were visited — no cycles, no unreachable nodes.
        return

    # Some nodes were not visited — they are part of or blocked by a cycle.
    offending = [i for i in range(n) if in_degree[i] > 0]

    # Identify which of the offending steps are actually in a cycle vs.
    # merely unreachable because they depend on a cycle.
    # Steps in a cycle: those reachable from themselves through the
    # remaining (unvisited) subgraph.
    remaining_set = set(offending)
    cycle_members: set[int] = set()

    # Simple DFS-based cycle detection on the remaining subgraph
    WHITE, GRAY, BLACK = 0, 1, 2
    color = {i: WHITE for i in remaining_set}

    def _dfs_find_cycle(node: int) -> bool:
        color[node] = GRAY
        for neighbor in adj[node]:
            if neighbor not in remaining_set:
                continue
            if color[neighbor] == GRAY:
                # Found a cycle
                cycle_members.add(node)
                cycle_members.add(neighbor)
                return True
            if color[neighbor] == WHITE:
                if _dfs_find_cycle(neighbor):
                    cycle_members.add(node)
                    return True
        color[node] = BLACK
        return False

    for node in remaining_set:
        if color[node] == WHITE:
            _dfs_find_cycle(node)

    # Build a descriptive error message
    step_descriptions: list[str] = []
    for i in offending:
        step_text = steps[i].get("step", f"<step {i}>")
        deps = steps[i].get("depends_on", [])
        in_cycle = " [IN CYCLE]" if i in cycle_members else " [BLOCKED BY CYCLE]"
        step_descriptions.append(
            f"  Step {i}: {step_text!r} (depends_on={deps}){in_cycle}"
        )

    unreachable_only = [i for i in offending if i not in cycle_members]

    parts = []
    if cycle_members:
        parts.append(
            f"Cycle detected among steps: {sorted(cycle_members)}"
        )
    if unreachable_only:
        parts.append(
            f"Unreachable steps (blocked by cycle): {sorted(unreachable_only)}"
        )

    message = (
        f"Plan dependency graph validation failed. "
        f"{' '.join(parts)}\n"
        f"Offending steps:\n" + "\n".join(step_descriptions)
    )

    raise PlanDependencyError(message, offending_steps=offending)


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

    # Validate the dependency graph: detect cycles and unreachable nodes
    _validate_dependency_graph(steps)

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
        except PlanDependencyError as exc:
            logger.error(
                "Plan dependency graph validation failed: %s. "
                "Returning single-step fallback plan.",
                exc,
            )
            return _make_fallback_plan(
                goal,
                error_note=f"Dependency graph error: {exc}",
            )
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
        except PlanDependencyError as exc:
            logger.error(
                "Regex fallback plan has dependency graph errors: %s. "
                "Using fallback plan.",
                exc,
            )
            return _make_fallback_plan(
                goal,
                error_note=f"Dependency graph error: {exc}",
            )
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
            # Validate the dependency graph of salvaged steps
            try:
                _validate_dependency_graph(salvaged)
            except PlanDependencyError as exc:
                logger.error(
                    "Salvaged plan has dependency graph errors: %s. "
                    "Returning single-step fallback plan.",
                    exc,
                )
                return _make_fallback_plan(
                    goal,
                    error_note=f"Dependency graph error in salvaged plan: {exc}",
                )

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


def validate_plan_steps(steps: list[PlanStep]) -> None:
    """Validate the dependency graph of a list of PlanStep objects.

    This is a convenience function for external consumers who want to
    validate a plan after construction.

    Parameters
    ----------
    steps:
        A list of :class:`PlanStep` objects.

    Raises
    ------
    PlanDependencyError
        If the dependency graph contains cycles or unreachable nodes.
    """
    step_dicts = [s.to_dict() for s in steps]
    _validate_dependency_graph(step_dicts)


class Planner:
    """Generates and revises plans for achieving goals.

    Uses a two-phase approach:
    1. Chain-of-thought analysis phase: reason about the problem
    2. Plan generation phase: produce concrete steps informed by the analysis
    """

    def __init__(self, llm: FluxLLM, *, enable_cot: bool = True):
        self.llm = llm
        self.enable_cot = enable_cot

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

    @staticmethod
    def _cot_system_prompt(available_tools: list[str] | None) -> str:
        """Return a (cached) chain-of-thought system prompt for *available_tools*."""
        tools_key: tuple[str, ...] | None = None
        if available_tools:
            tools_key = tuple(available_tools)
        return _build_cot_system_prompt(tools_key)

    def _generate_cot_analysis(
        self,
        goal: str,
        context: str = "",
        available_tools: list[str] | None = None,
    ) -> str:
        """Phase 1: Generate a chain-of-thought analysis of the goal.

        This prompts the LLM to reason about dependencies, failure points,
        resource requirements, and ordering constraints WITHOUT producing
        the actual plan. The output is plain text reasoning.

        Parameters
        ----------
        goal:
            The high-level goal to analyze.
        context:
            Optional additional context.
        available_tools:
            Optional list of available tool names.

        Returns
        -------
        str
            The chain-of-thought analysis text, or an empty string if
            the analysis fails (plan generation will proceed without it).
        """
        cot_system = self._cot_system_prompt(available_tools)

        tools_info = ""
        if available_tools:
            tools_info = f"\nAvailable tools: {', '.join(available_tools)}"

        cot_prompt = (
            f"Analyze the following goal before we create an execution plan.\n\n"
            f"## Goal\n{goal}\n"
            f"{tools_info}\n"
        )
        if context:
            cot_prompt += f"\n## Context\n{context}\n"

        cot_prompt += (
            "\nProvide a thorough chain-of-thought analysis covering:\n"
            "1. Goal decomposition — what sub-tasks are needed?\n"
            "2. Dependencies — what depends on what?\n"
            "3. Resource requirements — what files, tools, APIs are needed?\n"
            "4. Potential failure points — what could go wrong?\n"
            "5. Ordering constraints — what is the optimal sequence?\n"
            "6. Tool selection — which specific tools are best for each sub-task?\n"
            "7. Verification strategy — how to confirm each sub-task succeeded?\n"
            "\nWrite your analysis as plain text. Do NOT produce a plan or JSON."
        )

        try:
            analysis = self.llm.chat(cot_prompt, system=cot_system)
            if isinstance(analysis, str) and analysis.strip():
                logger.debug(
                    "Chain-of-thought analysis generated (%d chars).",
                    len(analysis),
                )
                return analysis.strip()
            logger.warning("Chain-of-thought analysis returned empty response.")
            return ""
        except Exception as exc:
            logger.warning(
                "Chain-of-thought analysis failed: %s (%s). "
                "Proceeding without analysis.",
                exc,
                type(exc).__name__,
            )
            return ""

    def _generate_cot_analysis_for_revision(
        self,
        working_memory: WorkingMemory,
        failure_reason: str = "",
    ) -> str:
        """Phase 1 for revision: Analyze what went wrong and how to fix it.

        Parameters
        ----------
        working_memory:
            The current working memory with goal, plan, and progress.
        failure_reason:
            Description of what went wrong.

        Returns
        -------
        str
            The chain-of-thought analysis text for revision.
        """
        cot_system = self._cot_system_prompt(None)

        completed = working_memory.plan[:working_memory.current_step]
        remaining = working_memory.plan[working_memory.current_step:]

        cot_prompt = (
            f"Analyze a plan revision scenario before we create the revised plan.\n\n"
            f"## Goal\n{working_memory.goal}\n\n"
            f"## Completed Steps\n"
            + "\n".join(f"- [done] {s}" for s in completed)
            + f"\n\n## Remaining Steps (current plan)\n"
            + "\n".join(f"- {s}" for s in remaining)
        )
        if failure_reason:
            cot_prompt += f"\n\n## Problem Encountered\n{failure_reason}"
        if working_memory.strategy != "default":
            cot_prompt += f"\n\n## Strategy Hint\n{working_memory.strategy}"

        cot_prompt += (
            "\n\nAnalyze this situation:\n"
            "1. What was accomplished so far?\n"
            "2. What went wrong and why?\n"
            "3. What dependencies or assumptions were violated?\n"
            "4. What alternative approaches could work?\n"
            "5. What ordering changes are needed?\n"
            "6. How can we avoid the same failure again?\n"
            "\nWrite your analysis as plain text. Do NOT produce a plan or JSON."
        )

        try:
            analysis = self.llm.chat(cot_prompt, system=cot_system)
            if isinstance(analysis, str) and analysis.strip():
                logger.debug(
                    "Revision chain-of-thought analysis generated (%d chars).",
                    len(analysis),
                )
                return analysis.strip()
            logger.warning("Revision chain-of-thought analysis returned empty.")
            return ""
        except Exception as exc:
            logger.warning(
                "Revision chain-of-thought analysis failed: %s (%s). "
                "Proceeding without analysis.",
                exc,
                type(exc).__name__,
            )
            return ""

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
        """Generate a structured plan with dependency and verification info.

        Uses a two-phase approach when ``enable_cot`` is True:
        1. Chain-of-thought analysis: reason about the problem
        2. Plan generation: produce concrete steps informed by the analysis
        """
        system = self._system_prompt(available_tools)

        # Phase 1: Chain-of-thought analysis
        cot_analysis = ""
        if self.enable_cot:
            cot_analysis = self._generate_cot_analysis(
                goal, context, available_tools
            )

        # Phase 2: Generate the concrete plan, using CoT as context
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

        if cot_analysis:
            prompt += (
                f"\n## Pre-Analysis (use this reasoning to inform your plan)\n"
                f"{cot_analysis}\n"
            )

        prompt += (
            "\nReturn a JSON array of step objects, each with 'step', "
            "'depends_on', and 'verify' fields."
        )

        try:
            parsed = self._call_llm_for_plan(prompt, system, goal)
            plan_steps = [
                PlanStep.from_dict(s, index=i) for i, s in enumerate(parsed)
            ]
            # Final validation of the constructed PlanStep list
            # (This is a safety net; _parse_plan_steps already validates,
            # but _safe_parse_llm_plan may have used salvage paths.)
            try:
                validate_plan_steps(plan_steps)
            except PlanDependencyError as dep_exc:
                logger.error(
                    "Final plan validation caught dependency error: %s. "
                    "Returning single-step fallback.",
                    dep_exc,
                )
                return [
                    PlanStep(
                        description=f"Directly attempt: {goal} [Dependency error: {dep_exc}]",
                        depends_on=[],
                        verify="Check that the goal was achieved",
                        index=0,
                    )
                ]
            return plan_steps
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
        """Revise the remaining plan, returning structured PlanStep objects.

        Uses a two-phase approach when ``enable_cot`` is True:
        1. Chain-of-thought analysis of what went wrong
        2. Revised plan generation informed by the analysis
        """
        system = self._system_prompt(None)

        completed = working_memory.plan[:working_memory.current_step]
        remaining = working_memory.plan[working_memory.current_step:]

        # Phase 1: Chain-of-thought analysis for revision
        cot_analysis = ""
        if self.enable_cot:
            cot_analysis = self._generate_cot_analysis_for_revision(
                working_memory, failure_reason
            )

        # Phase 2: Generate the revised plan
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

        if cot_analysis:
            prompt += (
                f"\n\n## Pre-Analysis (use this reasoning to inform your revised plan)\n"
                f"{cot_analysis}\n"
            )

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
            full_plan = completed_steps + new_steps

            # Validate the full revised plan's dependency graph
            try:
                validate_plan_steps(full_plan)
            except PlanDependencyError as dep_exc:
                logger.error(
                    "Revised plan dependency validation failed: %s. "
                    "Keeping original plan.",
                    dep_exc,
                )
                # Fall through to the original plan return below
                raise  # re-raise to hit the outer except

            return full_plan
        except PlanDependencyError:
            # Already logged above; fall through to return original plan
            pass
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