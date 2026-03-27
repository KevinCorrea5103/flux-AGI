"""Meta-Learner — learning to learn via MAML and Reptile.

Finds weight initializations where few gradient steps = good performance.
NOT few-shot prompting. Actual weight-space adaptation via backprop.
"""

from __future__ import annotations

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Callable


@dataclass
class TaskBatch:
    support_x: torch.Tensor  # [K, input_dim]
    support_y: torch.Tensor  # [K, output_dim]
    query_x: torch.Tensor    # [Q, input_dim]
    query_y: torch.Tensor    # [Q, output_dim]


class AdaptiveNetwork(nn.Module):
    """Supports functional forward pass with arbitrary weights (for MAML)."""

    def __init__(self, input_dim=64, hidden_dim=128, output_dim=10):
        super().__init__()
        self.l1 = nn.Linear(input_dim, hidden_dim)
        self.l2 = nn.Linear(hidden_dim, hidden_dim)
        self.l3 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x, params=None):
        if params is None:
            return self.l3(F.relu(self.l2(F.relu(self.l1(x)))))
        h = F.linear(x, params["l1.weight"], params["l1.bias"])
        h = F.relu(h)
        h = F.linear(h, params["l2.weight"], params["l2.bias"])
        h = F.relu(h)
        return F.linear(h, params["l3.weight"], params["l3.bias"])

    def get_params_dict(self):
        return {n: p.clone() for n, p in self.named_parameters()}


class MAML:
    """Model-Agnostic Meta-Learning — learn a starting point for fast adaptation."""

    def __init__(self, model, inner_lr=0.01, outer_lr=1e-3, inner_steps=5, first_order=False):
        self.model = model
        self.inner_lr = inner_lr
        self.inner_steps = inner_steps
        self.first_order = first_order
        self.meta_opt = torch.optim.Adam(model.parameters(), lr=outer_lr)

    def adapt(self, support_x, support_y, steps=None):
        steps = steps or self.inner_steps
        params = self.model.get_params_dict()
        for _ in range(steps):
            loss = F.mse_loss(self.model(support_x, params), support_y)
            grads = torch.autograd.grad(loss, params.values(), create_graph=not self.first_order)
            params = {n: p - self.inner_lr * g for (n, p), g in zip(params.items(), grads)}
        return params

    def meta_train_step(self, tasks: list[TaskBatch]) -> float:
        self.meta_opt.zero_grad()
        total = sum(
            F.mse_loss(self.model(t.query_x, params=self.adapt(t.support_x, t.support_y)), t.query_y)
            for t in tasks
        ) / len(tasks)
        total.backward()
        self.meta_opt.step()
        return total.item()


class Reptile:
    """Simpler first-order alternative to MAML."""

    def __init__(self, model, inner_lr=0.01, outer_lr=1e-3, inner_steps=10):
        self.model = model
        self.inner_lr = inner_lr
        self.outer_lr = outer_lr
        self.inner_steps = inner_steps

    def meta_train_step(self, tasks: list[TaskBatch]) -> float:
        original = copy.deepcopy(self.model.state_dict())
        meta_grad = {n: torch.zeros_like(p) for n, p in self.model.named_parameters()}
        total_loss = 0.0
        for task in tasks:
            self.model.load_state_dict(copy.deepcopy(original))
            opt = torch.optim.SGD(self.model.parameters(), lr=self.inner_lr)
            for _ in range(self.inner_steps):
                loss = F.mse_loss(self.model(task.support_x), task.support_y)
                opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                ql = F.mse_loss(self.model(task.query_x), task.query_y)
                total_loss += ql.item()
                for n, p in self.model.named_parameters():
                    meta_grad[n] += (p.data - original[n])
        self.model.load_state_dict(original)
        with torch.no_grad():
            for n, p in self.model.named_parameters():
                p.data += self.outer_lr * meta_grad[n] / len(tasks)
        return total_loss / len(tasks)


class MetaLearner:
    """Unified meta-learning system for Flux."""

    def __init__(self, input_dim=64, output_dim=10, hidden_dim=128,
                 method="reptile", inner_lr=0.01, outer_lr=1e-3, inner_steps=5):
        self.model = AdaptiveNetwork(input_dim, hidden_dim, output_dim)
        self.task_families: dict[str, Callable[[], TaskBatch]] = {}
        self.history: list[float] = []
        Engine = MAML if method == "maml" else Reptile
        self.engine = Engine(self.model, inner_lr=inner_lr, outer_lr=outer_lr, inner_steps=inner_steps)

    def register_task_family(self, name, generator):
        self.task_families[name] = generator

    def train_epoch(self, tasks_per_family=4):
        tasks = [gen() for gen in self.task_families.values() for _ in range(tasks_per_family)]
        if not tasks:
            return 0.0
        loss = self.engine.meta_train_step(tasks)
        self.history.append(loss)
        return loss

    def adapt_to_task(self, support_x, support_y):
        adapted = copy.deepcopy(self.model)
        opt = torch.optim.SGD(adapted.parameters(), lr=0.01)
        for _ in range(5):
            loss = F.mse_loss(adapted(support_x), support_y)
            opt.zero_grad(); loss.backward(); opt.step()
        return adapted

    def learning_progress(self):
        if len(self.history) < 10:
            return {"progress": 0.0, "current_loss": 0.0}
        early = sum(self.history[:10]) / 10
        recent = sum(self.history[-10:]) / 10
        return {"progress": max(0, 1.0 - recent / (early + 1e-8)), "current_loss": recent, "total_episodes": len(self.history)}
