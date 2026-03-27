"""Architecture Search — networks that evolve their own structure (DARTS).

The architecture IS a differentiable parameter optimized by backpropagation.
NOT an LLM generating network code.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any


class Identity(nn.Module):
    def forward(self, x): return x

class Zero(nn.Module):
    def forward(self, x): return torch.zeros_like(x)

class LinearOp(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.linear = nn.Linear(dim, dim)
    def forward(self, x): return self.linear(x)

class GatedLinear(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.linear = nn.Linear(dim, dim * 2)
    def forward(self, x):
        a, b = self.linear(x).chunk(2, dim=-1)
        return a * torch.sigmoid(b)

class BottleneckMLP(nn.Module):
    def __init__(self, dim, ratio=0.25):
        super().__init__()
        mid = max(1, int(dim * ratio))
        self.net = nn.Sequential(nn.Linear(dim, mid), nn.ReLU(), nn.Linear(mid, dim))
    def forward(self, x): return self.net(x)


CANDIDATE_OPS = {
    "identity": Identity, "linear": LinearOp,
    "gated_linear": GatedLinear, "bottleneck": BottleneckMLP,
}


class MixedOp(nn.Module):
    """Weighted mix of all candidate operations. Alpha = architecture parameter."""

    def __init__(self, dim, op_names=None):
        super().__init__()
        self.op_names = op_names or list(CANDIDATE_OPS.keys())
        self.ops = nn.ModuleList()
        for name in self.op_names:
            cls = CANDIDATE_OPS[name]
            self.ops.append(cls() if name in ("identity", "zero") else cls(dim))
        self.alpha = nn.Parameter(torch.zeros(len(self.ops)))

    def forward(self, x):
        w = F.softmax(self.alpha, dim=0)
        return sum(wi * op(x) for wi, op in zip(w, self.ops))

    def dominant_op(self):
        w = F.softmax(self.alpha, dim=0)
        idx = w.argmax().item()
        return self.op_names[idx], w[idx].item()


class DARTSCell(nn.Module):
    def __init__(self, dim, n_nodes=4):
        super().__init__()
        self.n_nodes = n_nodes
        self.edges = nn.ModuleDict()
        for i in range(n_nodes):
            for j in range(i + 1, n_nodes):
                self.edges[f"{i}_{j}"] = MixedOp(dim)
        self.output_proj = nn.Linear(dim * n_nodes, dim)

    def forward(self, x):
        nodes = [x]
        for j in range(1, self.n_nodes):
            inputs = [self.edges[f"{i}_{j}"](nodes[i]) for i in range(j)]
            nodes.append(sum(inputs))
        return self.output_proj(torch.cat(nodes, dim=-1))


class ArchitectSearch(nn.Module):
    """Differentiable architecture search. Structure is a learned parameter."""

    def __init__(self, input_dim=64, output_dim=10, n_cells=3, n_nodes=4, hidden_dim=128):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.cells = nn.ModuleList([DARTSCell(hidden_dim, n_nodes) for _ in range(n_cells)])
        self.output_head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, output_dim))

    def forward(self, x):
        h = self.input_proj(x)
        for cell in self.cells:
            h = h + cell(h)
        return self.output_head(h)

    def weight_params(self):
        return [p for n, p in self.named_parameters() if "alpha" not in n]

    def arch_params(self):
        return [p for n, p in self.named_parameters() if "alpha" in n]

    def architecture_description(self) -> dict[str, Any]:
        desc = {}
        for ci, cell in enumerate(self.cells):
            cell_desc = {}
            for name, edge in cell.edges.items():
                op, w = edge.dominant_op()
                cell_desc[name] = {"op": op, "weight": round(w, 3)}
            desc[f"cell_{ci}"] = cell_desc
        return desc

    def harden(self):
        desc = self.architecture_description()
        for cell in self.cells:
            for edge in cell.edges.values():
                with torch.no_grad():
                    winner = edge.alpha.argmax()
                    edge.alpha.fill_(-100)
                    edge.alpha[winner] = 100
        return desc

    def complexity_cost(self):
        cost = torch.tensor(0.0)
        op_costs = {"zero": 0, "identity": 0.1, "linear": 1, "gated_linear": 1.5, "bottleneck": 2}
        for cell in self.cells:
            for edge in cell.edges.values():
                w = F.softmax(edge.alpha, dim=0)
                for i, name in enumerate(edge.op_names):
                    cost = cost + w[i] * op_costs.get(name, 1.0)
        return cost
