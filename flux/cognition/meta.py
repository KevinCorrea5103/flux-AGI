"""Meta-Cognition — the agent's ability to think about its own thinking.

This is Flux's 'inner critic': it monitors performance, detects errors,
evaluates confidence, and suggests strategy changes.

Includes an EvolutionTracker that records before/after performance metrics
for each improvement and stores evolution lineage as a scored DAG.
"""

from __future__ import annotations

import logging
import socket
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from flux.llm.client import FluxLLM
from flux.memory.working import WorkingMemory

logger = logging.getLogger(__name__)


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


@dataclass
class PerformanceSnapshot:
    """A point-in-time capture of performance metrics."""
    response_time: float  # seconds
    error_rate: float  # 0.0 – 1.0
    confidence_scores: dict[str, float]  # dimension → score
    timestamp: float = field(default_factory=time.time)

    @property
    def aggregate_confidence(self) -> float:
        """Mean of all confidence scores, or 0.0 if empty."""
        if not self.confidence_scores:
            return 0.0
        return sum(self.confidence_scores.values()) / len(self.confidence_scores)


@dataclass
class FitnessDelta:
    """Quantified change between two performance snapshots."""
    response_time_delta: float  # negative is better (faster)
    error_rate_delta: float  # negative is better (fewer errors)
    confidence_delta: float  # positive is better
    per_dimension: dict[str, float] = field(default_factory=dict)

    @property
    def compound_score(self) -> float:
        """Single scalar summarising the improvement.

        Positive → net improvement, negative → regression.
        Weights: confidence improvement is most valuable, then error-rate
        reduction, then response-time reduction.
        """
        return (
            self.confidence_delta * 0.5
            + (-self.error_rate_delta) * 0.3
            + (-self.response_time_delta) * 0.2
        )

    @property
    def is_beneficial(self) -> bool:
        return self.compound_score > 0.0


@dataclass
class EvolutionNode:
    """A single node in the evolution DAG."""
    node_id: str
    description: str
    dimension: str  # which aspect was targeted (e.g. "correctness")
    before: PerformanceSnapshot
    after: PerformanceSnapshot
    fitness_delta: FitnessDelta
    parent_ids: list[str] = field(default_factory=list)
    child_ids: list[str] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)
    reverted: bool = False


@dataclass
class RollbackRecord:
    """Captures details about a rollback operation."""
    rolled_back_node_id: str
    restored_parent_ids: list[str]
    reason: str
    metrics_delta: FitnessDelta
    timestamp: float = field(default_factory=time.time)


class EvolutionTracker:
    """Records each improvement's before/after metrics and maintains a scored DAG.

    The DAG allows the meta-cognition layer to:
    * Recommend reverting harmful changes (negative fitness delta).
    * Prioritise dimensions that yield the highest compound gains.
    * Trace the full lineage of how the system evolved.
    * Rollback changes whose post-metrics regressed below a configurable threshold.
    """

    def __init__(self, regression_threshold: float = 0.0) -> None:
        # node_id → EvolutionNode
        self._nodes: dict[str, EvolutionNode] = {}
        # Roots are nodes with no parents
        self._root_ids: set[str] = set()
        # Active node IDs — the current "head" states of the DAG
        self._active_ids: set[str] = set()
        # History of rollback operations
        self._rollback_history: list[RollbackRecord] = []
        # Configurable threshold: if compound_score < this, the change is
        # considered a regression and eligible for automatic rollback.
        self.regression_threshold: float = regression_threshold

    # ------------------------------------------------------------------
    # Core helpers
    # ------------------------------------------------------------------

    @staticmethod
    def compute_fitness_delta(
        before: PerformanceSnapshot,
        after: PerformanceSnapshot,
    ) -> FitnessDelta:
        """Compute the fitness delta between two snapshots."""
        per_dim: dict[str, float] = {}
        all_dims = set(before.confidence_scores) | set(after.confidence_scores)
        for dim in all_dims:
            b = before.confidence_scores.get(dim, 0.0)
            a = after.confidence_scores.get(dim, 0.0)
            per_dim[dim] = a - b

        return FitnessDelta(
            response_time_delta=after.response_time - before.response_time,
            error_rate_delta=after.error_rate - before.error_rate,
            confidence_delta=after.aggregate_confidence - before.aggregate_confidence,
            per_dimension=per_dim,
        )

    # ------------------------------------------------------------------
    # DAG mutation
    # ------------------------------------------------------------------

    def record_improvement(
        self,
        description: str,
        dimension: str,
        before: PerformanceSnapshot,
        after: PerformanceSnapshot,
        parent_ids: list[str] | None = None,
    ) -> EvolutionNode:
        """Record an improvement attempt and insert it into the DAG."""
        parent_ids = parent_ids or []
        node_id = uuid.uuid4().hex[:12]
        delta = self.compute_fitness_delta(before, after)

        node = EvolutionNode(
            node_id=node_id,
            description=description,
            dimension=dimension,
            before=before,
            after=after,
            fitness_delta=delta,
            parent_ids=list(parent_ids),
        )

        # Wire into DAG
        for pid in parent_ids:
            if pid in self._nodes:
                self._nodes[pid].child_ids.append(node_id)
            # The child supersedes its parents as active
            self._active_ids.discard(pid)

        if not parent_ids:
            self._root_ids.add(node_id)

        self._nodes[node_id] = node
        self._active_ids.add(node_id)
        return node

    def mark_reverted(self, node_id: str) -> None:
        """Flag a node as reverted (harmful change rolled back)."""
        if node_id in self._nodes:
            self._nodes[node_id].reverted = True
            self._active_ids.discard(node_id)

    # ------------------------------------------------------------------
    # Rollback
    # ------------------------------------------------------------------

    def rollback(self, node_id: str, reason: str | None = None) -> RollbackRecord | None:
        """Roll back an evolution node, restoring its parent(s) as active.

        This method:
        1. Marks the target node as reverted in the DAG.
        2. Restores each parent node as active (un-reverted).
        3. Logs the rollback reason and the metrics delta of the reverted node.
        4. Returns a ``RollbackRecord`` with full details, or ``None`` if the
           node ID was not found.

        Parameters
        ----------
        node_id:
            The ID of the evolution node to roll back.
        reason:
            Human-readable explanation for why the rollback is happening.
            Defaults to a generic message if not supplied.
        """
        node = self._nodes.get(node_id)
        if node is None:
            logger.warning("Rollback requested for unknown node_id=%s", node_id)
            return None

        if node.reverted:
            logger.info(
                "Node %s is already reverted; returning existing rollback info.",
                node_id,
            )
            # Still produce a record so the caller gets feedback
            reason = reason or "Node was already reverted."
            record = RollbackRecord(
                rolled_back_node_id=node_id,
                restored_parent_ids=[],
                reason=reason,
                metrics_delta=node.fitness_delta,
            )
            self._rollback_history.append(record)
            return record

        # Default reason
        if reason is None:
            reason = (
                f"Compound score {node.fitness_delta.compound_score:.4f} "
                f"fell below regression threshold {self.regression_threshold:.4f}."
            )

        # 1. Mark the node as reverted
        node.reverted = True
        self._active_ids.discard(node_id)

        # 2. Restore parent nodes as active
        restored_parents: list[str] = []
        for pid in node.parent_ids:
            parent = self._nodes.get(pid)
            if parent is not None:
                # Only restore if the parent isn't itself reverted
                if not parent.reverted:
                    self._active_ids.add(pid)
                    restored_parents.append(pid)
                    logger.info(
                        "Restored parent node %s as active after rollback of %s.",
                        pid,
                        node_id,
                    )
                else:
                    logger.info(
                        "Parent node %s is itself reverted; not restoring.",
                        pid,
                    )

        # If the node was a root with no parents, re-add it to roots tracking
        # but it stays reverted — there's nothing to restore.
        if not node.parent_ids:
            logger.info(
                "Rolled-back node %s has no parents (root node); "
                "no prior state to restore.",
                node_id,
            )

        # 3. Build the rollback record
        record = RollbackRecord(
            rolled_back_node_id=node_id,
            restored_parent_ids=restored_parents,
            reason=reason,
            metrics_delta=node.fitness_delta,
        )
        self._rollback_history.append(record)

        logger.info(
            "Rolled back node %s (dimension=%s, compound_score=%.4f). "
            "Reason: %s. Restored parents: %s.",
            node_id,
            node.dimension,
            node.fitness_delta.compound_score,
            reason,
            restored_parents,
        )

        return record

    def auto_rollback_regressions(self) -> list[RollbackRecord]:
        """Automatically roll back any active nodes whose compound score
        is below ``self.regression_threshold``.

        Returns a list of ``RollbackRecord`` for every node that was
        rolled back.
        """
        records: list[RollbackRecord] = []
        # Snapshot active IDs to avoid mutating the set during iteration
        candidates = list(self._active_ids)
        for nid in candidates:
            node = self._nodes.get(nid)
            if node is None or node.reverted:
                continue
            if node.fitness_delta.compound_score < self.regression_threshold:
                reason = (
                    f"Auto-rollback: compound score "
                    f"{node.fitness_delta.compound_score:.4f} < "
                    f"threshold {self.regression_threshold:.4f}."
                )
                record = self.rollback(nid, reason=reason)
                if record is not None:
                    records.append(record)
        return records

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get_node(self, node_id: str) -> EvolutionNode | None:
        return self._nodes.get(node_id)

    @property
    def all_nodes(self) -> list[EvolutionNode]:
        return list(self._nodes.values())

    @property
    def root_ids(self) -> set[str]:
        return set(self._root_ids)

    @property
    def active_ids(self) -> set[str]:
        """Return the set of currently active (non-reverted head) node IDs."""
        return set(self._active_ids)

    @property
    def rollback_history(self) -> list[RollbackRecord]:
        """Return the full history of rollback operations."""
        return list(self._rollback_history)

    def harmful_changes(self) -> list[EvolutionNode]:
        """Return nodes whose fitness delta is negative and not yet reverted."""
        return [
            n for n in self._nodes.values()
            if not n.fitness_delta.is_beneficial and not n.reverted
        ]

    def recommend_reverts(self) -> list[EvolutionNode]:
        """Alias for harmful_changes — nodes the meta-cognition layer should revert."""
        return self.harmful_changes()

    def best_dimensions(self, top_k: int = 5) -> list[tuple[str, float]]:
        """Return dimensions ranked by cumulative compound gain.

        Useful for prioritising which aspects to improve next.
        """
        dim_scores: dict[str, float] = {}
        for node in self._nodes.values():
            if node.reverted:
                continue
            for dim, delta in node.fitness_delta.per_dimension.items():
                dim_scores[dim] = dim_scores.get(dim, 0.0) + delta
        ranked = sorted(dim_scores.items(), key=lambda kv: kv[1], reverse=True)
        return ranked[:top_k]

    def lineage(self, node_id: str) -> list[EvolutionNode]:
        """Walk ancestors back to roots, returning the path (root-first)."""
        path: list[EvolutionNode] = []
        visited: set[str] = set()
        stack = [node_id]
        while stack:
            nid = stack.pop()
            if nid in visited or nid not in self._nodes:
                continue
            visited.add(nid)
            node = self._nodes[nid]
            path.append(node)
            stack.extend(node.parent_ids)
        path.reverse()
        return path

    def descendants(self, node_id: str) -> list[EvolutionNode]:
        """Return all descendants of a node (BFS)."""
        result: list[EvolutionNode] = []
        visited: set[str] = set()
        queue = [node_id]
        while queue:
            nid = queue.pop(0)
            if nid in visited or nid not in self._nodes:
                continue
            visited.add(nid)
            node = self._nodes[nid]
            if nid != node_id:
                result.append(node)
            queue.extend(node.child_ids)
        return result

    def cumulative_fitness(self) -> float:
        """Sum of compound scores across all non-reverted nodes."""
        return sum(
            n.fitness_delta.compound_score
            for n in self._nodes.values()
            if not n.reverted
        )

    def reset(self) -> None:
        self._nodes.clear()
        self._root_ids.clear()
        self._active_ids.clear()
        self._rollback_history.clear()


# Exception types we consider "network/timeout/malformed" errors
_NETWORK_AND_PARSE_ERRORS = (
    ConnectionError,
    TimeoutError,
    socket.timeout,
    OSError,
    ValueError,
    KeyError,
    TypeError,
    AttributeError,
)

META_SYSTEM = """You are the meta-cognitive module of Flux, an AGI system.
Your job is to evaluate the agent's own performance with brutal honesty.

You monitor for:
1. Logical errors in reasoning
2. Gaps in knowledge or context
3. Strategy effectiveness
4. Whether the current approach is likely to succeed
5. Signs that the agent is stuck in a loop
6. Evolution fitness — whether recent changes improved or degraded performance

Be concise but precise. If something is wrong, say it clearly."""


def _safe_failure_reflection(failure_mode: str) -> Reflection:
    """Return a safe default Reflection for when an LLM call fails."""
    return Reflection(
        confidence=Confidence.CRITICAL_FAILURE,
        scores={},
        analysis="Meta-cognitive LLM call failed.",
        failure_mode=failure_mode,
        suggested_strategy=None,
    )


class MetaCognition:
    """
    The self-reflective layer — monitors and evaluates Flux's own cognition.

    Three levels of operation:
    1. Step evaluation — after each execution step
    2. Strategy evaluation — after multiple steps, should we change approach?
    3. Goal evaluation — is this goal achievable with current resources?

    Also owns an EvolutionTracker that maintains a scored DAG of all
    improvements, enabling data-driven decisions about what to keep,
    revert, or prioritise.
    """

    def __init__(self, llm: FluxLLM, regression_threshold: float = 0.0):
        self.llm = llm
        self.reflection_history: list[Reflection] = []
        self.evolution_tracker = EvolutionTracker(
            regression_threshold=regression_threshold,
        )

    # ------------------------------------------------------------------
    # Snapshot helpers
    # ------------------------------------------------------------------

    def _snapshot_from_recent(self, window: int = 5) -> PerformanceSnapshot:
        """Build a PerformanceSnapshot from the most recent reflections."""
        recent = self.reflection_history[-window:] if self.reflection_history else []

        # Aggregate scores across recent reflections
        dim_totals: dict[str, float] = {}
        dim_counts: dict[str, int] = {}
        error_count = 0
        for r in recent:
            if r.confidence in (Confidence.LOW, Confidence.CRITICAL_FAILURE):
                error_count += 1
            for dim, score in r.scores.items():
                dim_totals[dim] = dim_totals.get(dim, 0.0) + score
                dim_counts[dim] = dim_counts.get(dim, 0) + 1

        avg_scores = {
            dim: dim_totals[dim] / dim_counts[dim] for dim in dim_totals
        }
        error_rate = error_count / max(len(recent), 1)

        return PerformanceSnapshot(
            response_time=0.0,  # filled in by caller if needed
            error_rate=error_rate,
            confidence_scores=avg_scores,
        )

    # ------------------------------------------------------------------
    # Step evaluation
    # ------------------------------------------------------------------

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

        # Capture a before-snapshot so we can track evolution
        before_snapshot = self._snapshot_from_recent()
        step_start = time.monotonic()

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
        except _NETWORK_AND_PARSE_ERRORS as exc:
            reflection = _safe_failure_reflection(
                f"extract_json failed during evaluate_step: {type(exc).__name__}: {exc}"
            )
            self.reflection_history.append(reflection)
            return reflection
        except Exception:
            # Catch-all for any other unexpected errors
            reflection = _safe_failure_reflection(
                "extract_json failed during evaluate_step: unexpected error"
            )
            self.reflection_history.append(reflection)
            return reflection

        try:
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
        except _NETWORK_AND_PARSE_ERRORS as exc:
            reflection = _safe_failure_reflection(
                f"Malformed response during evaluate_step parsing: {type(exc).__name__}: {exc}"
            )
            self.reflection_history.append(reflection)
            return reflection

        self.reflection_history.append(reflection)

        # Record evolution: after-snapshot includes this new reflection
        elapsed = time.monotonic() - step_start
        after_snapshot = self._snapshot_from_recent()
        after_snapshot = PerformanceSnapshot(
            response_time=elapsed,
            error_rate=after_snapshot.error_rate,
            confidence_scores=after_snapshot.confidence_scores,
            timestamp=after_snapshot.timestamp,
        )

        # Determine the dominant dimension that changed most
        delta = EvolutionTracker.compute_fitness_delta(before_snapshot, after_snapshot)
        best_dim = max(delta.per_dimension, key=lambda d: abs(delta.per_dimension[d]), default="general")

        node = self.evolution_tracker.record_improvement(
            description=step,
            dimension=best_dim,
            before=before_snapshot,
            after=after_snapshot,
        )

        # Automatically roll back any regressions below the threshold
        self.evolution_tracker.auto_rollback_regressions()

        return reflection

    def evaluate_strategy(self, working_memory: WorkingMemory) -> str | None:
        """Should we change our overall approach?"""
        if len(self.reflection_history) < 2:
            return None
        recent = self.reflection_history[-5:]
        low_count = sum(
            1 for r in recent
            if r.confidence in (Confidence.LOW, Confidence.CRITICAL_FAILURE)
        )
        if low_count >= 2:
            history_text = "\n".join(f"- [{r.confidence.value}] {r.analysis}" for r in recent)
            try:
                response = self.llm.think(
                    f"The agent is struggling:\n{history_text}\n\n"
                    f"Goal: {working_memory.goal}\n"
                    f"Suggest a different approach. Plain text.",
                    system=META_SYSTEM, temperature=0.8,
                )
                return response.content.strip()
            except Exception:
                return None
        return None

    def should_stop(self, working_memory: WorkingMemory) -> tuple[bool, str]:
        """Should the agent stop?"""
        if not self.reflection_history:
            return False, ""
        recent = self.reflection_history[-3:]
        critical = sum(1 for r in recent if r.confidence == Confidence.CRITICAL_FAILURE)
        if critical >= 2:
            return True, "Repeated critical failures."
        return False, ""

    def get_confidence_trend(self) -> list[str]:
        """Recent confidence levels."""
        return [r.confidence.value for r in self.reflection_history[-10:]]

    def reset(self) -> None:
        """Clear reflection history for a new task."""
        self.reflection_history.clear()