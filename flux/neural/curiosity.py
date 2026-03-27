"""Curiosity Engine — intrinsic motivation through prediction error.

RND (Random Network Distillation) + ICM (Intrinsic Curiosity Module).
NOT an LLM deciding what's interesting. A neural network producing a
scalar reward from pure prediction error.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RNDNetwork(nn.Module):
    """Fixed random target + trained predictor. Novel states = high prediction error."""

    def __init__(self, state_dim=64, hidden_dim=256, output_dim=128):
        super().__init__()
        self.target = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )
        for p in self.target.parameters():
            p.requires_grad = False
        self.predictor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )
        self._mean, self._var, self._count = 0.0, 1.0, 0

    def curiosity_reward(self, state):
        with torch.no_grad():
            target_out = self.target(state)
        pred_out = self.predictor(state)
        reward = (target_out - pred_out).pow(2).mean(dim=-1)
        # Normalize
        self._count += 1
        alpha = 1.0 / self._count
        bm, bv = reward.mean().item(), reward.var().item() + 1e-8
        self._mean = (1 - alpha) * self._mean + alpha * bm
        self._var = (1 - alpha) * self._var + alpha * bv
        return (reward - self._mean) / (self._var ** 0.5 + 1e-8)

    def train_step(self, state):
        with torch.no_grad():
            target_out = self.target(state)
        return F.mse_loss(self.predictor(state), target_out)


class ICMModule(nn.Module):
    """Forward + inverse model. Curiosity = forward prediction error."""

    def __init__(self, state_dim=64, action_dim=4, feature_dim=128):
        super().__init__()
        self.feature_net = nn.Sequential(nn.Linear(state_dim, 256), nn.ReLU(), nn.Linear(256, feature_dim))
        self.forward_model = nn.Sequential(nn.Linear(feature_dim + action_dim, 256), nn.ReLU(), nn.Linear(256, feature_dim))
        self.inverse_model = nn.Sequential(nn.Linear(feature_dim * 2, 256), nn.ReLU(), nn.Linear(256, action_dim))

    def forward(self, state, action, next_state):
        phi = self.feature_net(state)
        phi_next = self.feature_net(next_state)
        phi_next_pred = self.forward_model(torch.cat([phi, action], -1))
        action_pred = self.inverse_model(torch.cat([phi, phi_next], -1))
        curiosity = (phi_next_pred - phi_next.detach()).pow(2).mean(dim=-1)
        return {
            "curiosity": curiosity,
            "forward_loss": F.mse_loss(phi_next_pred, phi_next.detach()),
            "inverse_loss": F.mse_loss(action_pred, action),
            "total_loss": F.mse_loss(phi_next_pred, phi_next.detach()) + 0.2 * F.mse_loss(action_pred, action),
        }


class CuriosityEngine(nn.Module):
    """Combined RND + ICM for robust intrinsic motivation."""

    def __init__(self, state_dim=64, action_dim=4, rnd_weight=0.5, icm_weight=0.5):
        super().__init__()
        self.rnd = RNDNetwork(state_dim)
        self.icm = ICMModule(state_dim, action_dim)
        self.rnd_weight = rnd_weight
        self.icm_weight = icm_weight
        self.history: list[float] = []

    def intrinsic_reward(self, state, action, next_state):
        rnd_r = self.rnd.curiosity_reward(state)
        icm_out = self.icm(state, action, next_state)
        combined = self.rnd_weight * rnd_r + self.icm_weight * icm_out["curiosity"]
        self.history.append(combined.mean().item())
        if len(self.history) > 10000:
            self.history = self.history[-5000:]
        return combined

    def compute_loss(self, state, action, next_state):
        return self.rnd.train_step(state) + self.icm(state, action, next_state)["total_loss"]

    def exploration_progress(self):
        if len(self.history) < 100:
            return {"progress": 0.0, "current": 0.0, "initial": 0.0}
        early = sum(self.history[:50]) / 50
        recent = sum(self.history[-50:]) / 50
        return {"progress": max(0, 1.0 - recent / (early + 1e-8)), "current": recent, "initial": early}
