"""Orchestrator — Level 2: Dynamic routing, communication, coordination.

The Orchestrator is the central hub that:
1. Routes tasks to the most appropriate specialized module (LLMde)
2. Manages communication between modules via shared embeddings
3. Coordinates multi-module workflows for complex tasks
4. Adapts routing strategy based on P-implicado state

Implements:
- Dynamic Router: RL-based task routing with attention over modules
- Blackboard: Shared workspace where modules read/write hypotheses
- Communication Protocol: Shared embedding space for inter-module transfer

The routing decision considers:
- Task nature (what type of processing is needed)
- Module load (current utilization)
- P-implicado state (parasympathetic → efficient routing, sympathetic → exploratory)
- Historical performance (which module did best on similar tasks)
"""

from __future__ import annotations

import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, field
from typing import Any, Callable
from collections import defaultdict


@dataclass
class LLMde:
    """A specialized model/module in the swarm.

    Each LLMde has:
    - A specialty (what it's good at)
    - A performance history
    - A current load estimate
    - An embedding profile (for routing)
    """
    name: str
    specialty: str
    embedding_dim: int = 64
    performance: float = 0.5
    load: float = 0.0
    tasks_completed: int = 0
    tasks_failed: int = 0
    profile_embedding: torch.Tensor | None = None

    def __post_init__(self):
        if self.profile_embedding is None:
            self.profile_embedding = torch.randn(self.embedding_dim) * 0.1

    def success_rate(self) -> float:
        total = self.tasks_completed + self.tasks_failed
        return self.tasks_completed / max(1, total)

    def update_performance(self, success: bool, quality: float = 1.0):
        if success:
            self.tasks_completed += 1
            self.performance = 0.9 * self.performance + 0.1 * quality
        else:
            self.tasks_failed += 1
            self.performance = 0.9 * self.performance + 0.1 * 0.0
        self.load = max(0, self.load - 0.1)


@dataclass
class BlackboardEntry:
    """A hypothesis/result posted to the shared blackboard."""
    author: str              # which LLMde posted this
    content_type: str        # "hypothesis", "result", "question", "observation"
    embedding: torch.Tensor  # content in shared embedding space
    metadata: dict = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    relevance_score: float = 0.0
    consumed_by: list[str] = field(default_factory=list)


class SharedEmbeddingSpace(nn.Module):
    """Shared embedding space for inter-module communication.

    All modules project their outputs into this shared space,
    enabling cross-modal communication (language ↔ vision ↔ reasoning).
    """

    def __init__(self, shared_dim: int = 64, n_modalities: int = 8):
        super().__init__()
        self.shared_dim = shared_dim

        # Projection heads: modality-specific → shared space
        self.projectors: nn.ModuleDict = nn.ModuleDict()

        # Alignment loss keeps projections coherent
        self.temperature = nn.Parameter(torch.tensor(0.07))

    def register_modality(self, name: str, input_dim: int):
        """Register a new modality/module's embedding dimension."""
        self.projectors[name] = nn.Sequential(
            nn.Linear(input_dim, self.shared_dim),
            nn.LayerNorm(self.shared_dim),
            nn.ReLU(),
            nn.Linear(self.shared_dim, self.shared_dim),
            nn.LayerNorm(self.shared_dim),
        )

    def project(self, name: str, x: torch.Tensor) -> torch.Tensor:
        """Project a modality-specific embedding into shared space."""
        if name not in self.projectors:
            raise ValueError(f"Modality '{name}' not registered")
        return F.normalize(self.projectors[name](x), dim=-1)

    def similarity(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Cosine similarity in shared space."""
        return F.cosine_similarity(a, b, dim=-1)

    def alignment_loss(self, pairs: list[tuple[str, torch.Tensor, str, torch.Tensor]]) -> torch.Tensor:
        """Contrastive loss to align embeddings across modalities.

        pairs: [(modality_a, tensor_a, modality_b, tensor_b), ...]
        Positive pairs should be semantically similar across modalities.
        """
        if not pairs:
            return torch.tensor(0.0)

        total_loss = torch.tensor(0.0)
        for mod_a, x_a, mod_b, x_b in pairs:
            z_a = self.project(mod_a, x_a)
            z_b = self.project(mod_b, x_b)
            # InfoNCE contrastive loss
            logits = torch.matmul(z_a, z_b.t()) / self.temperature.abs().clamp(min=0.01)
            labels = torch.arange(z_a.shape[0], device=z_a.device)
            total_loss = total_loss + F.cross_entropy(logits, labels)

        return total_loss / len(pairs)


class DynamicRouter(nn.Module):
    """RL-based task router with attention over available modules.

    Given a task embedding, produces a probability distribution over
    available LLMdes. The routing considers:
    - Task-module similarity (attention)
    - Module load (availability)
    - Historical performance
    - P-implicado operating mode
    """

    def __init__(self, task_dim: int = 64, module_dim: int = 64, hidden_dim: int = 128):
        super().__init__()
        self.task_encoder = nn.Sequential(
            nn.Linear(task_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, module_dim),
        )

        # Attention: task queries, module profiles are keys
        self.attention = nn.MultiheadAttention(
            embed_dim=module_dim, num_heads=4, batch_first=True,
        )

        # Value head for routing decision
        self.route_head = nn.Sequential(
            nn.Linear(module_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        self.optimizer = torch.optim.Adam(self.parameters(), lr=1e-3)

    def forward(
        self,
        task_embedding: torch.Tensor,
        module_profiles: torch.Tensor,
        module_loads: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Route a task to the best module.

        Args:
            task_embedding: [B, task_dim]
            module_profiles: [B, N_modules, module_dim]
            module_loads: [B, N_modules] current load (0=free, 1=full)

        Returns:
            routing_probs: [B, N_modules] probability of each module
        """
        B, N, D = module_profiles.shape

        # Encode task
        task_enc = self.task_encoder(task_embedding).unsqueeze(1)  # [B, 1, D]

        # Attention: task attends to module profiles
        attn_out, _ = self.attention(task_enc, module_profiles, module_profiles)
        attn_out = attn_out.squeeze(1)  # [B, D]

        # Score each module
        scores = self.route_head(module_profiles).squeeze(-1)  # [B, N]

        # Add task-module similarity
        similarity = torch.bmm(
            task_enc, module_profiles.transpose(1, 2)
        ).squeeze(1)  # [B, N]
        scores = scores + similarity

        # Penalize loaded modules
        if module_loads is not None:
            scores = scores - 5.0 * module_loads  # heavily penalize full modules

        return F.softmax(scores, dim=-1)

    def train_from_outcome(
        self,
        task_embedding: torch.Tensor,
        module_profiles: torch.Tensor,
        chosen_module: int,
        reward: float,
    ):
        """Update routing policy based on outcome."""
        self.optimizer.zero_grad()
        probs = self.forward(task_embedding.unsqueeze(0), module_profiles.unsqueeze(0))
        log_prob = probs[0, chosen_module].log()
        loss = -log_prob * reward  # REINFORCE
        loss.backward()
        nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        self.optimizer.step()


class Blackboard:
    """Shared workspace for inter-module communication.

    Modules post hypotheses, observations, and results.
    Other modules can read relevant entries based on similarity.
    The blackboard is the "pizarra" from the architecture.
    """

    def __init__(self, max_entries: int = 1000):
        self.entries: list[BlackboardEntry] = []
        self.max_entries = max_entries

    def post(self, entry: BlackboardEntry):
        """Post a new entry to the blackboard."""
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            # Remove oldest low-relevance entries
            self.entries.sort(key=lambda e: e.relevance_score, reverse=True)
            self.entries = self.entries[:self.max_entries // 2]

    def query(
        self,
        query_embedding: torch.Tensor,
        top_k: int = 5,
        content_type: str | None = None,
        exclude_author: str | None = None,
    ) -> list[BlackboardEntry]:
        """Find the most relevant entries for a query.

        Args:
            query_embedding: what we're looking for
            top_k: how many entries to return
            content_type: filter by type (optional)
            exclude_author: exclude entries by this module (optional)
        """
        candidates = self.entries
        if content_type:
            candidates = [e for e in candidates if e.content_type == content_type]
        if exclude_author:
            candidates = [e for e in candidates if e.author != exclude_author]

        if not candidates:
            return []

        # Compute similarities
        for entry in candidates:
            entry.relevance_score = F.cosine_similarity(
                query_embedding.unsqueeze(0),
                entry.embedding.unsqueeze(0),
            ).item()

        # Sort by relevance
        candidates.sort(key=lambda e: e.relevance_score, reverse=True)
        return candidates[:top_k]

    def get_recent(self, n: int = 10) -> list[BlackboardEntry]:
        """Get the N most recent entries."""
        return sorted(self.entries, key=lambda e: e.timestamp, reverse=True)[:n]

    def clear_old(self, max_age_seconds: float = 3600):
        """Remove entries older than max_age."""
        now = time.time()
        self.entries = [e for e in self.entries if now - e.timestamp < max_age_seconds]


class Orchestrator:
    """Level 2: The complete orchestration system.

    Coordinates multiple LLMdes (specialized modules) through:
    - Dynamic routing (which module handles which task)
    - Blackboard communication (shared hypothesis space)
    - Shared embedding space (cross-modal transfer)
    - Performance tracking (who does what best)

    Usage:
        orch = Orchestrator(embedding_dim=64)

        # Register specialized modules
        orch.register_module(LLMde("language", "text_processing"))
        orch.register_module(LLMde("vision", "image_analysis"))
        orch.register_module(LLMde("reasoning", "logic_planning"))

        # Route a task
        task_emb = torch.randn(64)
        module, confidence = orch.route_task(task_emb, task_type="reasoning")

        # Post results to blackboard
        orch.post_result(module.name, result_embedding, "hypothesis")

        # Get relevant context from blackboard
        context = orch.get_context(query_embedding, top_k=3)
    """

    def __init__(self, embedding_dim: int = 64):
        self.embedding_dim = embedding_dim
        self.modules: dict[str, LLMde] = {}
        self.router = DynamicRouter(embedding_dim, embedding_dim)
        self.blackboard = Blackboard()
        self.shared_space = SharedEmbeddingSpace(embedding_dim)

        # Performance tracking
        self.routing_history: list[dict] = []
        self.task_counts: dict[str, int] = defaultdict(int)

    def register_module(self, module: LLMde):
        """Register a new specialized module."""
        self.modules[module.name] = module
        self.shared_space.register_modality(module.name, self.embedding_dim)

    def route_task(
        self,
        task_embedding: torch.Tensor,
        task_type: str | None = None,
        mode: str = "PARASYMPATHETIC",
    ) -> tuple[LLMde, float]:
        """Route a task to the best available module.

        Returns (selected_module, confidence).
        """
        if not self.modules:
            raise ValueError("No modules registered")

        modules_list = list(self.modules.values())
        N = len(modules_list)

        # Build module profiles tensor
        profiles = torch.stack([m.profile_embedding for m in modules_list]).unsqueeze(0)
        loads = torch.tensor([m.load for m in modules_list]).unsqueeze(0)

        # Get routing probabilities
        with torch.no_grad():
            probs = self.router(
                task_embedding.unsqueeze(0),
                profiles,
                loads,
            ).squeeze(0)

        # In sympathetic mode, add more exploration
        if mode == "SYMPATHETIC":
            noise = torch.randn_like(probs) * 0.2
            probs = F.softmax(probs + noise, dim=0)

        # Select module
        idx = probs.argmax().item()
        selected = modules_list[idx]
        confidence = probs[idx].item()

        # Update load
        selected.load = min(1.0, selected.load + 0.2)

        # Log routing
        self.routing_history.append({
            "module": selected.name,
            "confidence": confidence,
            "task_type": task_type,
            "mode": mode,
        })
        if len(self.routing_history) > 10000:
            self.routing_history = self.routing_history[-5000:]

        self.task_counts[selected.name] += 1

        return selected, confidence

    def report_outcome(
        self,
        module_name: str,
        success: bool,
        quality: float = 1.0,
        task_embedding: torch.Tensor | None = None,
    ):
        """Report the outcome of a routed task for learning."""
        if module_name in self.modules:
            self.modules[module_name].update_performance(success, quality)

        # Train router
        if task_embedding is not None and module_name in self.modules:
            modules_list = list(self.modules.values())
            profiles = torch.stack([m.profile_embedding for m in modules_list])
            idx = next(i for i, m in enumerate(modules_list) if m.name == module_name)
            reward = quality if success else -0.5
            self.router.train_from_outcome(task_embedding, profiles, idx, reward)

    def post_result(
        self,
        author: str,
        embedding: torch.Tensor,
        content_type: str = "result",
        metadata: dict | None = None,
    ):
        """Post a result to the blackboard for other modules to consume."""
        # Project into shared space
        if author in self.shared_space.projectors:
            with torch.no_grad():
                shared_emb = self.shared_space.project(author, embedding.unsqueeze(0)).squeeze(0)
        else:
            shared_emb = embedding

        self.blackboard.post(BlackboardEntry(
            author=author,
            content_type=content_type,
            embedding=shared_emb,
            metadata=metadata or {},
        ))

    def get_context(
        self,
        query_embedding: torch.Tensor,
        top_k: int = 5,
        exclude_author: str | None = None,
    ) -> list[BlackboardEntry]:
        """Get relevant context from the blackboard."""
        return self.blackboard.query(query_embedding, top_k, exclude_author=exclude_author)

    def get_status(self) -> dict[str, Any]:
        """Full orchestrator status."""
        return {
            "modules": {
                name: {
                    "specialty": m.specialty,
                    "performance": round(m.performance, 3),
                    "success_rate": round(m.success_rate(), 3),
                    "load": round(m.load, 2),
                    "tasks": m.tasks_completed + m.tasks_failed,
                }
                for name, m in self.modules.items()
            },
            "blackboard_entries": len(self.blackboard.entries),
            "routing_history": len(self.routing_history),
            "task_distribution": dict(self.task_counts),
        }
