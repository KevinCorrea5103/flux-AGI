"""Neurosymbolic Reasoner — hybrid neural + symbolic reasoning engine.

Combines LLM reasoning (neural) with rule-based logic (symbolic)
to produce verified, explainable conclusions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from flux.llm.client import FluxLLM


@dataclass
class Rule:
    """A symbolic rule with a condition and action."""
    name: str
    description: str
    condition: Callable[[dict[str, Any]], bool]
    action: Callable[[dict[str, Any]], dict[str, Any]]
    priority: int = 0


@dataclass
class ReasoningResult:
    """The result of a neurosymbolic reasoning cycle."""
    conclusion: str
    facts: dict[str, Any]
    rules_fired: list[str]
    neural_reasoning: str
    verified: bool
    confidence: float


class NeuroSymbolicReasoner:
    """
    Hybrid reasoning engine that combines:
    1. Neural extraction — LLM extracts structured facts from unstructured input
    2. Symbolic inference — rules fire on extracted facts to produce inferences
    3. Neural synthesis — LLM produces final output constrained by symbolic results
    """

    def __init__(self, llm: FluxLLM):
        self.llm = llm
        self.rules: list[Rule] = []
        self.facts: dict[str, Any] = {}
        self._register_default_rules()

    def _register_default_rules(self) -> None:
        """Register built-in reasoning rules."""
        self.add_rule(Rule(
            name="contradiction_detector",
            description="Detects contradictions in facts",
            condition=lambda facts: any(
                f"not_{k}" in facts and facts[f"not_{k}"] == facts.get(k)
                for k in facts if not k.startswith("not_")
            ),
            action=lambda facts: {"violation": "contradiction_detected", "facts": facts},
            priority=10,
        ))

        self.add_rule(Rule(
            name="confidence_gate",
            description="Flags low-confidence assertions",
            condition=lambda facts: any(
                isinstance(v, dict) and v.get("confidence", 1.0) < 0.3
                for v in facts.values()
            ),
            action=lambda facts: {
                "warning": "low_confidence_assertion",
                "items": [
                    k for k, v in facts.items()
                    if isinstance(v, dict) and v.get("confidence", 1.0) < 0.3
                ],
            },
            priority=5,
        ))

        self.add_rule(Rule(
            name="completeness_check",
            description="Checks if required fields are present",
            condition=lambda facts: facts.get("_required") and any(
                r not in facts for r in facts["_required"]
            ),
            action=lambda facts: {
                "violation": "missing_required",
                "missing": [r for r in facts.get("_required", []) if r not in facts],
            },
            priority=8,
        ))

    def add_rule(self, rule: Rule) -> None:
        """Add a symbolic reasoning rule."""
        self.rules.append(rule)
        self.rules.sort(key=lambda r: r.priority, reverse=True)

    def reason(
        self,
        input_text: str,
        context: str = "",
        additional_facts: dict[str, Any] | None = None,
    ) -> ReasoningResult:
        """Run a full neurosymbolic reasoning cycle."""

        # Phase 1: NEURAL — extract structured facts from input
        facts = self._neural_extract(input_text, context)
        if additional_facts:
            facts.update(additional_facts)
        self.facts = facts

        # Phase 2: SYMBOLIC — apply rules to extracted facts
        rules_fired = []
        violations = []
        for rule in self.rules:
            try:
                if rule.condition(facts):
                    result = rule.action(facts)
                    rules_fired.append(rule.name)
                    if result.get("violation"):
                        violations.append(result)
            except Exception:
                continue

        # Phase 3: NEURAL — synthesize conclusion constrained by symbolic results
        conclusion, neural_reasoning, confidence = self._neural_synthesize(
            input_text, facts, rules_fired, violations, context
        )

        return ReasoningResult(
            conclusion=conclusion,
            facts=facts,
            rules_fired=rules_fired,
            neural_reasoning=neural_reasoning,
            verified=len(violations) == 0,
            confidence=confidence,
        )

    def _neural_extract(self, input_text: str, context: str) -> dict[str, Any]:
        """Use LLM to extract structured facts from unstructured input."""
        prompt = (
            f"Extract structured facts from this input.\n\n"
            f"## Input\n{input_text}\n\n"
        )
        if context:
            prompt += f"## Context\n{context}\n\n"
        prompt += (
            "Return a JSON object where keys are fact names and values are "
            "the fact values. Include a 'confidence' field (0-1) for each "
            "uncertain fact. Be thorough but precise."
        )

        try:
            return self.llm.extract_json(prompt)
        except Exception:
            return {"raw_input": input_text, "extraction_failed": True}

    def _neural_synthesize(
        self,
        input_text: str,
        facts: dict[str, Any],
        rules_fired: list[str],
        violations: list[dict],
        context: str,
    ) -> tuple[str, str, float]:
        """Produce final conclusion, constrained by symbolic verification."""
        prompt = (
            f"Synthesize a conclusion based on this analysis.\n\n"
            f"## Original Input\n{input_text}\n\n"
            f"## Extracted Facts\n{facts}\n\n"
            f"## Rules Fired\n{rules_fired}\n\n"
        )
        if violations:
            prompt += f"## VIOLATIONS DETECTED\n{violations}\n\n"
            prompt += "You MUST address these violations in your conclusion.\n"

        prompt += (
            "Return JSON: {\"conclusion\": \"...\", \"reasoning\": \"...\", "
            "\"confidence\": 0.0-1.0}"
        )

        try:
            result = self.llm.extract_json(prompt)
            return (
                result.get("conclusion", "Unable to conclude"),
                result.get("reasoning", ""),
                float(result.get("confidence", 0.5)),
            )
        except Exception:
            return ("Synthesis failed", "Error in neural synthesis", 0.1)

    def clear_facts(self) -> None:
        self.facts.clear()
