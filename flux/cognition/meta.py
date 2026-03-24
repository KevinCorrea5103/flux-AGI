"""Meta-Cognition — the agent's ability to think about its own thinking.

This is Flux's 'inner critic': it monitors performance, detects errors,
evaluates confidence, and suggests strategy changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from flux.llm.client import FluxLLM
from flux.memory.working import WorkingMemory


class Confidence(Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    CRITICAL_FAILURE = "critical_failure"


@dataclass
class Reflection:
    """Result of a meta-cognitive evaluation."""
    confidence: Confidence
    scores: dict[str, float]  # rubric dimension → score
    analysis: str
    failure_mode: str | None = None
    suggested_strategy: str | None = None


META_SYSTEM = """You are the meta-cognitive module of Flux, an AGI system.
Your job is to evaluate the agent's own performance with brutal honesty.

You monitor for:
1. Logical errors in reasoning
2. Gaps in knowledge or context
3. Strategy effectiveness
4. Whether the current approach is likely to succeed
5. Signs that the agent is stuck in a loop

Be concise but precise. If something is wrong, say it clearly."""


class MetaCognition:
    """
    The self-reflective layer — monitors and evaluates Flux's own cognition.

    Three levels of operation:
    1. Step evaluation — after each execution step
    2. Strategy evaluation — after multiple steps, should we change approach?
    3. Goal evaluation — is this goal achievable with current resources?
    """

    def __init__(self, llm: FluxLLM):
        self.llm = llm
        self.reflection_history: list[Reflection] = []

    def evaluate_step(
        self,
        step: str,
        result: dict[str, Any],
        working_memory: WorkingMemory,
    ) -> Reflection:
        """Evaluate the outcome of a single execution step."""
        rubric = {
            "correctness": "Did the step achieve what it was supposed to?",
            "progress": "Did we make meaningful progress toward the goal?",
            "efficiency": "Was this the best use of resources?",
            "consistency": "Does the result align with what we know?",
        }

        context = working_memory.to_context_string()
        content = (
            f"Step: {step}\n"
            f"Result: {result}\n"
            f"Context:\n{context}"
        )

        prompt = (
            f"Evaluate this execution step.\n\n"
            f"{content}\n\n"
            f"Respond with JSON:\n"
            f'{{"confidence": "high|medium|low|critical_failure",\n'
            f' "scores": {{"correctness": 1-10, "progress": 1-10, '
            f'"efficiency": 1-10, "consistency": 1-10}},\n'
            f' "analysis": "brief analysis",\n'
            f' "failure_mode": "what could go wrong or null",\n'
            f' "suggested_strategy": "new approach or null"}}'
        )

        try:
            data = self.llm.extract_json(prompt, system=META_SYSTEM)
        except Exception:
            # If meta-cognition fails, assume medium confidence
            return Reflection(
                confidence=Confidence.MEDIUM,
                scores={k: 5.0 for k in rubric},
                analysis="Meta-cognitive evaluation failed — proceeding with caution.",
            )

        confidence = Confidence.MEDIUM
        try:
            confidence = Confidence(data.get("confidence", "medium"))
        except ValueError:
            pass

        reflection = Reflection(
            confidence=confidence,
            scores=data.get("scores", {}),
            analysis=data.get("analysis", ""),
            failure_mode=data.get("failure_mode"),
            suggested_strategy=data.get("suggested_strategy"),
        )

        self.reflection_history.append(reflection)
        return reflection

    def evaluate_strategy(self, working_memory: WorkingMemory) -> str | None:
        """
        Higher-level evaluation: should we change our overall approach?
        Called after multiple steps or when confidence drops.
        """
        if len(self.reflection_history) < 2:
            return None

        recent = self.reflection_history[-5:]
        low_confidence_count = sum(
            1 for r in recent
            if r.confidence in (Confidence.LOW, Confidence.CRITICAL_FAILURE)
        )

        # If most recent evaluations are low confidence, suggest change
        if low_confidence_count >= 2:
            history_text = "\n".join(
                f"- [{r.confidence.value}] {r.analysis}" for r in recent
            )
            prompt = (
                f"The agent has been struggling. Recent evaluations:\n\n"
                f"{history_text}\n\n"
                f"Current goal: {working_memory.goal}\n"
                f"Current strategy: {working_memory.strategy}\n\n"
                f"Suggest a fundamentally different approach. "
                f"Be specific and actionable. Return a plain text strategy."
            )
            response = self.llm.think(prompt, system=META_SYSTEM, temperature=0.8)
            return response.content.strip()

        return None

    def should_stop(self, working_memory: WorkingMemory) -> tuple[bool, str]:
        """Determine if the agent should stop — either success or giving up."""
        if not self.reflection_history:
            return False, ""

        recent = self.reflection_history[-3:]

        # Check for repeated critical failures
        critical_count = sum(
            1 for r in recent if r.confidence == Confidence.CRITICAL_FAILURE
        )
        if critical_count >= 2:
            return True, "Repeated critical failures — stopping to avoid wasting resources."

        # Check for being stuck in a loop
        if len(self.reflection_history) >= 6:
            analyses = [r.analysis for r in self.reflection_history[-6:]]
            unique = set(analyses)
            if len(unique) <= 2:
                return True, "Stuck in a loop — repeating the same evaluations."

        return False, ""

    def get_confidence_trend(self) -> list[str]:
        """Get recent confidence levels for display."""
        return [r.confidence.value for r in self.reflection_history[-10:]]

    def reset(self) -> None:
        self.reflection_history.clear()
