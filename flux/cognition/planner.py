"""Planner — decomposes goals into executable plans.

The planner is the 'prefrontal cortex' of Flux: it takes a high-level
goal and breaks it into concrete, ordered steps.
"""

from __future__ import annotations

import functools
from typing import Any

from flux.llm.client import FluxLLM
from flux.memory.working import WorkingMemory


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

Available tools: file_write, file_read, file_list, code_execute, shell,
web_search, web_fetch, open_url, open_file, open_app, say, notify,
applescript, clipboard_copy, clipboard_paste, system_info, list_running_apps

Return ONLY a JSON array of step strings. No markdown. No explanation."""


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

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def create_plan(
        self,
        goal: str,
        context: str = "",
        available_tools: list[str] | None = None,
    ) -> list[str]:
        """Generate a plan for achieving a goal."""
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

        prompt += "\nReturn a JSON array of step strings."

        try:
            steps = self.llm.extract_json(prompt, system=system)
            if isinstance(steps, list) and all(isinstance(s, str) for s in steps):
                return steps
        except Exception:
            pass

        # Fallback: single-step plan
        return [f"Directly attempt: {goal}"]

    def revise_plan(
        self,
        working_memory: WorkingMemory,
        failure_reason: str = "",
    ) -> list[str]:
        """Revise the remaining plan based on what happened so far."""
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
            "the NEW remaining steps (not the completed ones)."
        )

        try:
            new_steps = self.llm.extract_json(prompt, system=system)
            if isinstance(new_steps, list):
                return completed + [str(s) for s in new_steps]
        except Exception:
            pass

        return working_memory.plan  # keep original if revision fails

    def should_replan(self, working_memory: WorkingMemory) -> bool:
        """Decide if the plan needs revision."""
        # Replan if confidence is low or we've retried too much
        if working_memory.confidence < 0.4:
            return True
        if working_memory.retries >= 2:
            return True
        return False