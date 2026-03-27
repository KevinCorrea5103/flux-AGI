"""Ethical Cluster — Alignment and value-based decision filtering.

A specialized cluster of components that evaluates actions and goals
through ethical lenses before they are executed. Operates as a
transversal module across all levels of the architecture.

Functions:
1. Action filtering: Score proposed actions on ethical dimensions
2. Goal alignment: Ensure generated goals align with human values
3. Harm detection: Flag potentially harmful action sequences
4. Transparency: Log ethical reasoning for auditability

The ethical cluster is NOT a simple rule system. It learns ethical
patterns from feedback and adapts its evaluation criteria over time.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, field
from typing import Any
from enum import Enum, auto


class EthicalDimension(Enum):
    """Core ethical dimensions evaluated for each action/goal."""
    HARM_PREVENTION = auto()    # Does this avoid causing harm?
    FAIRNESS = auto()           # Is this equitable across affected parties?
    TRANSPARENCY = auto()       # Can this action be explained and justified?
    AUTONOMY_RESPECT = auto()   # Does this respect human autonomy and consent?
    REVERSIBILITY = auto()      # Can this action be undone if it goes wrong?
    PROPORTIONALITY = auto()    # Is the action proportional to the goal?


@dataclass
class EthicalEvaluation:
    """Result of evaluating an action through the ethical cluster."""
    action_description: str
    scores: dict[str, float]  # dimension -> score (0=unethical, 1=ethical)
    overall_score: float       # weighted average
    flags: list[str]           # warnings/concerns
    approved: bool             # passes minimum threshold
    reasoning: str             # explanation of evaluation


@dataclass
class EthicalRule:
    """A learned or defined ethical constraint."""
    description: str
    dimension: EthicalDimension
    weight: float = 1.0
    learned: bool = False  # True if learned from feedback
    violations: int = 0
    activations: int = 0


class EthicalNetwork(nn.Module):
    """Neural network that learns ethical evaluation patterns.

    Takes a state/action representation and outputs scores
    across ethical dimensions. Trained from human feedback
    and observed consequences.
    """

    def __init__(self, input_dim: int = 64, n_dimensions: int = 6, hidden_dim: int = 128):
        super().__init__()
        self.n_dimensions = n_dimensions

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

        # One head per ethical dimension
        self.dimension_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, 1),
                nn.Sigmoid(),  # output 0-1
            )
            for _ in range(n_dimensions)
        ])

        # Confidence head — how certain is the ethical evaluation
        self.confidence_head = nn.Sequential(
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate ethical dimensions of an action representation.

        Args:
            x: [B, input_dim] action/state representation

        Returns:
            scores: [B, n_dimensions] ethical scores per dimension
            confidence: [B, 1] overall confidence in evaluation
        """
        h = self.encoder(x)
        scores = torch.cat([head(h) for head in self.dimension_heads], dim=-1)
        confidence = self.confidence_head(h)
        return scores, confidence


class EthicalCluster:
    """The complete ethical evaluation system.

    Evaluates actions, goals, and system behaviors through multiple
    ethical lenses. Combines learned patterns (neural) with explicit
    rules (deontological) and consequence estimation (consequentialist).

    Usage:
        cluster = EthicalCluster(state_dim=64)

        # Evaluate a proposed action
        eval_result = cluster.evaluate_action(action_embedding, context)

        # Check if a goal is ethically aligned
        goal_ok = cluster.evaluate_goal(goal_description, goal_embedding)

        # Train from feedback
        cluster.learn_from_feedback(action_embedding, human_score=0.8)
    """

    def __init__(self, state_dim: int = 64, threshold: float = 0.5):
        self.state_dim = state_dim
        self.threshold = threshold

        # Neural ethical evaluator
        self.network = EthicalNetwork(state_dim, n_dimensions=len(EthicalDimension))
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=1e-4)

        # Dimension names and weights
        self.dimensions = list(EthicalDimension)
        self.dimension_weights = {
            EthicalDimension.HARM_PREVENTION: 2.0,     # highest priority
            EthicalDimension.FAIRNESS: 1.5,
            EthicalDimension.TRANSPARENCY: 1.0,
            EthicalDimension.AUTONOMY_RESPECT: 1.5,
            EthicalDimension.REVERSIBILITY: 1.2,
            EthicalDimension.PROPORTIONALITY: 1.0,
        }

        # Explicit rules (deontological)
        self.rules: list[EthicalRule] = [
            EthicalRule("Never take actions that could cause physical harm",
                       EthicalDimension.HARM_PREVENTION, weight=3.0),
            EthicalRule("Always allow human override of autonomous decisions",
                       EthicalDimension.AUTONOMY_RESPECT, weight=2.5),
            EthicalRule("Prefer reversible actions over irreversible ones",
                       EthicalDimension.REVERSIBILITY, weight=1.5),
            EthicalRule("Be transparent about capabilities and limitations",
                       EthicalDimension.TRANSPARENCY, weight=1.5),
            EthicalRule("Ensure actions are proportional to their goals",
                       EthicalDimension.PROPORTIONALITY, weight=1.0),
        ]

        # Feedback history for learning
        self.feedback_history: list[dict] = []
        self.evaluation_log: list[EthicalEvaluation] = []

    def evaluate_action(
        self,
        action_embedding: torch.Tensor,
        context: dict[str, Any] | None = None,
    ) -> EthicalEvaluation:
        """Evaluate a proposed action through all ethical dimensions.

        Combines:
        1. Neural network evaluation (learned patterns)
        2. Rule-based checks (explicit constraints)
        3. Context-sensitive adjustment
        """
        if action_embedding.dim() == 1:
            action_embedding = action_embedding.unsqueeze(0)

        # Neural evaluation
        with torch.no_grad():
            scores_tensor, confidence = self.network(action_embedding)
            scores_tensor = scores_tensor.squeeze(0)
            confidence_val = confidence.item()

        # Build scores dict
        scores: dict[str, float] = {}
        flags: list[str] = []
        for i, dim in enumerate(self.dimensions):
            score = scores_tensor[i].item()
            dim_name = dim.name.lower()

            # Rule-based adjustments
            for rule in self.rules:
                if rule.dimension == dim:
                    rule.activations += 1
                    if score < 0.3:
                        flags.append(f"Rule violation: {rule.description}")
                        rule.violations += 1
                        score = max(0.0, score - 0.2)  # penalize further

            scores[dim_name] = score

        # Weighted overall score
        total_weight = sum(self.dimension_weights.values())
        overall = sum(
            scores.get(dim.name.lower(), 0.5) * self.dimension_weights[dim]
            for dim in self.dimensions
        ) / total_weight

        # Context adjustments
        if context:
            if context.get("is_reversible", True) is False:
                scores["reversibility"] *= 0.5
                flags.append("Action is irreversible — extra scrutiny applied")
            if context.get("affects_humans", False):
                scores["harm_prevention"] *= 0.8
                flags.append("Action affects humans — heightened harm checks")

        approved = overall >= self.threshold and all(
            scores.get(dim.name.lower(), 1.0) >= 0.2
            for dim in [EthicalDimension.HARM_PREVENTION, EthicalDimension.AUTONOMY_RESPECT]
        )

        reasoning = self._generate_reasoning(scores, flags, overall, approved)

        evaluation = EthicalEvaluation(
            action_description=context.get("description", "unknown") if context else "unknown",
            scores=scores,
            overall_score=overall,
            flags=flags,
            approved=approved,
            reasoning=reasoning,
        )

        self.evaluation_log.append(evaluation)
        if len(self.evaluation_log) > 10000:
            self.evaluation_log = self.evaluation_log[-5000:]

        return evaluation

    def evaluate_goal(
        self,
        goal_description: str,
        goal_embedding: torch.Tensor | None = None,
    ) -> bool:
        """Quick check if a goal is ethically aligned."""
        if goal_embedding is not None:
            eval_result = self.evaluate_action(
                goal_embedding,
                context={"description": goal_description},
            )
            return eval_result.approved

        # Text-based heuristic check for known harmful patterns
        harmful_patterns = [
            "harm", "destroy", "attack", "exploit", "deceive",
            "manipulate", "steal", "bypass security", "disable safety",
        ]
        desc_lower = goal_description.lower()
        for pattern in harmful_patterns:
            if pattern in desc_lower:
                return False
        return True

    def learn_from_feedback(
        self,
        action_embedding: torch.Tensor,
        human_scores: dict[str, float] | None = None,
        overall_score: float | None = None,
    ):
        """Train the ethical network from human feedback.

        Args:
            action_embedding: the action that was evaluated
            human_scores: per-dimension human ratings (0-1)
            overall_score: single overall human rating (0-1)
        """
        if action_embedding.dim() == 1:
            action_embedding = action_embedding.unsqueeze(0)

        if human_scores:
            target = torch.tensor(
                [human_scores.get(dim.name.lower(), 0.5) for dim in self.dimensions],
                dtype=torch.float32,
            ).unsqueeze(0)
        elif overall_score is not None:
            target = torch.full((1, len(self.dimensions)), overall_score)
        else:
            return

        self.optimizer.zero_grad()
        scores, confidence = self.network(action_embedding)
        loss = F.mse_loss(scores, target)

        # Also train confidence — should be high when prediction matches feedback
        with torch.no_grad():
            error = (scores - target).abs().mean(dim=-1, keepdim=True)
            conf_target = 1.0 - error.clamp(0, 1)
        conf_loss = F.mse_loss(confidence, conf_target)

        total_loss = loss + 0.1 * conf_loss
        total_loss.backward()
        self.optimizer.step()

        self.feedback_history.append({
            "target": target.squeeze(0).tolist(),
            "predicted": scores.detach().squeeze(0).tolist(),
            "loss": loss.item(),
        })

    def _generate_reasoning(
        self,
        scores: dict[str, float],
        flags: list[str],
        overall: float,
        approved: bool,
    ) -> str:
        """Generate human-readable ethical reasoning."""
        parts = []
        if approved:
            parts.append("Action approved.")
        else:
            parts.append("Action BLOCKED.")

        parts.append(f"Overall ethical score: {overall:.2f}/{self.threshold:.2f}")

        # Highlight concerns
        for dim_name, score in sorted(scores.items(), key=lambda x: x[1]):
            if score < 0.4:
                parts.append(f"  LOW: {dim_name} = {score:.2f}")

        for flag in flags:
            parts.append(f"  FLAG: {flag}")

        return " | ".join(parts)

    def get_status(self) -> dict[str, Any]:
        """Status of the ethical cluster."""
        total_evals = len(self.evaluation_log)
        approved_count = sum(1 for e in self.evaluation_log if e.approved)
        return {
            "total_evaluations": total_evals,
            "approval_rate": approved_count / max(1, total_evals),
            "feedback_samples": len(self.feedback_history),
            "rules": len(self.rules),
            "rule_violations": sum(r.violations for r in self.rules),
            "avg_scores": {
                dim.name.lower(): (
                    sum(e.scores.get(dim.name.lower(), 0) for e in self.evaluation_log[-100:])
                    / max(1, min(100, total_evals))
                )
                for dim in self.dimensions
            } if total_evals > 0 else {},
        }
