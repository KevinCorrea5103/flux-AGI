"""Working Memory — the agent's short-term scratchpad and active context."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class ThoughtTrace:
    """A single step in the agent's reasoning trace."""
    action: str
    result: Any
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class WorkingMemory:
    """
    Short-term memory that holds the current cognitive state.

    This is the agent's 'consciousness' — what it's currently
    thinking about, working on, and aware of.
    """

    # Current objective
    goal: str = ""
    sub_goals: list[str] = field(default_factory=list)

    # Active plan
    plan: list[str] = field(default_factory=list)
    current_step: int = 0

    # Reasoning trace — the chain of thoughts
    trace: list[ThoughtTrace] = field(default_factory=list)

    # Scratchpad for intermediate computations
    scratch: dict[str, Any] = field(default_factory=dict)

    # Retrieved context from long-term memory
    retrieved_memories: list[dict[str, Any]] = field(default_factory=list)

    # Active strategy (can be changed by meta-cognition)
    strategy: str = "default"

    # Confidence in current approach (updated by meta-cognition)
    confidence: float = 1.0

    # Number of retries on current step
    retries: int = 0
    max_retries: int = 3

    def add_thought(self, action: str, result: Any, **metadata: Any) -> None:
        """Record a step in the reasoning trace."""
        self.trace.append(ThoughtTrace(
            action=action,
            result=result,
            metadata=metadata,
        ))

    def get_recent_thoughts(self, n: int = 10) -> list[ThoughtTrace]:
        """Get the most recent thoughts."""
        return self.trace[-n:]

    def to_context_string(self) -> str:
        """Serialize working memory into a context string for the LLM."""
        parts = []
        if self.goal:
            parts.append(f"## Current Goal\n{self.goal}")
        if self.sub_goals:
            parts.append(
                "## Sub-goals\n" + "\n".join(f"- {g}" for g in self.sub_goals)
            )
        if self.plan:
            plan_lines = []
            for i, step in enumerate(self.plan):
                marker = ">>>" if i == self.current_step else "   "
                status = "done" if i < self.current_step else "pending"
                plan_lines.append(f"{marker} [{status}] {i + 1}. {step}")
            parts.append("## Plan\n" + "\n".join(plan_lines))
        if self.strategy != "default":
            parts.append(f"## Active Strategy\n{self.strategy}")
        if self.retrieved_memories:
            mem_lines = [
                f"- [{m.get('type', '?')}] {m.get('content', '')[:200]}"
                for m in self.retrieved_memories[:5]
            ]
            parts.append("## Retrieved Memories\n" + "\n".join(mem_lines))
        if self.trace:
            recent = self.get_recent_thoughts(5)
            thought_lines = [
                f"- [{t.action}] {str(t.result)[:150]}" for t in recent
            ]
            parts.append("## Recent Thoughts\n" + "\n".join(thought_lines))
        if self.scratch:
            parts.append(
                "## Scratchpad\n"
                + "\n".join(f"- {k}: {v}" for k, v in self.scratch.items())
            )
        return "\n\n".join(parts)

    def reset(self) -> None:
        """Clear working memory for a new task."""
        self.goal = ""
        self.sub_goals.clear()
        self.plan.clear()
        self.current_step = 0
        self.trace.clear()
        self.scratch.clear()
        self.retrieved_memories.clear()
        self.strategy = "default"
        self.confidence = 1.0
        self.retries = 0

    def advance_plan(self) -> str | None:
        """Move to the next plan step. Returns the new step or None if done."""
        self.current_step += 1
        self.retries = 0
        if self.current_step < len(self.plan):
            return self.plan[self.current_step]
        return None

    @property
    def is_plan_complete(self) -> bool:
        return len(self.plan) > 0 and self.current_step >= len(self.plan)

    @property
    def current_plan_step(self) -> str | None:
        if 0 <= self.current_step < len(self.plan):
            return self.plan[self.current_step]
        return None
