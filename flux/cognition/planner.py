"""Planner — decomposes goals into executable plans.

The planner is the 'prefrontal cortex' of Flux: it takes a high-level
goal and breaks it into concrete, ordered steps.
"""

from __future__ import annotations

from typing import Any

from flux.llm.client import FluxLLM
from flux.memory.working import WorkingMemory


PLANNER_SYSTEM = """You are the planning module of Flux, an AGI system.
Your job is to decompose a goal into a concrete, ordered plan of action steps.

Rules:
1. Each step must be a single, atomic action
2. Steps should be ordered by dependency
3. Be specific — "search for X" not "gather information"
4. Include verification steps where important
5. Keep plans concise — 3-7 steps for most tasks
6. Consider what tools are available: web_search, code_execute, file_read, file_write, shell

Return ONLY a JSON array of step strings."""


class Planner:
    """Generates and revises plans for achieving goals."""

    def __init__(self, llm: FluxLLM):
        self.llm = llm

    def create_plan(
        self,
        goal: str,
        context: str = "",
        available_tools: list[str] | None = None,
    ) -> list[str]:
        """Generate a plan for achieving a goal."""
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
            steps = self.llm.extract_json(prompt, system=PLANNER_SYSTEM)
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
            new_steps = self.llm.extract_json(prompt, system=PLANNER_SYSTEM)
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
