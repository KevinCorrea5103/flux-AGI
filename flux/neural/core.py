"""Neural AGI Core v3 — P-implicado (Implied Purpose) Architecture.

Three-level hierarchy:
  Level 1 (Base): WorldModel, CuriosityEngine, DNC, RL Policy
  Level 2 (Orchestration): Dynamic routing, meta-learning
  Level 3 (Purpose): P-implicado metric + Goal Engine

Operating modes:
  Parasympathetic: Stable system → efficiency, consolidation, low lr
  Sympathetic: Crisis detected → alert, high exploration, rapid adaptation
"""

from __future__ import annotations

import copy
import math
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque
from dataclasses import dataclass
from typing import Any

from flux.neural.world_model import WorldModel
from flux.neural.curiosity import CuriosityEngine
from flux.neural.architect import ArchitectSearch
from flux.neural.dnc import DNC
from flux.neural.meta_learner import MetaLearner
from flux.neural.purpose import PImplicado, OperatingMode


@dataclass
class Experience:
    state: torch.Tensor
    action: int
    reward: float
    next_state: torch.Tensor
    done: bool
    intrinsic_reward: float = 0.0


class ReplayBuffer:
    def __init__(self, capacity=100000):
        self.buffer: deque[Experience] = deque(maxlen=capacity)

    def push(self, exp: Experience):
        self.buffer.append(exp)

    def sample(self, batch_size):
        batch = random.sample(list(self.buffer), min(batch_size, len(self.buffer)))
        return batch

    def __len__(self):
        return len(self.buffer)


def safe_tensor(t: torch.Tensor) -> torch.Tensor:
    """Replace NaN/Inf with zero."""
    return torch.where(torch.isfinite(t), t, torch.zeros_like(t))


class NeuralAGICore(nn.Module):
    """Integrated Neural AGI with P-implicado (Implied Purpose)."""

    def __init__(self, obs_dim=8, action_dim=4, latent_dim=64, hidden_dim=256,
                 mem_slots=64, mem_width=32, n_read_heads=2,
                 curiosity_weight=0.5, gamma=0.99, device="cpu"):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        self.curiosity_weight = curiosity_weight
        self.gamma = gamma
        self.device = torch.device(device)

        # ═══ Level 1: Base Modules ═══
        self.world_model = WorldModel(obs_dim, action_dim, latent_dim, hidden_dim)
        self.curiosity = CuriosityEngine(latent_dim, action_dim)
        self.memory = DNC(latent_dim, latent_dim, hidden_dim, mem_slots, mem_width, n_read_heads)

        # RL encoder (separate from world model — prevents NaN propagation)
        self.rl_encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.Tanh(),  # bounded output prevents explosion
        )

        # Policy with architecture search
        self.policy = ArchitectSearch(
            latent_dim, action_dim, n_cells=2, n_nodes=3, hidden_dim=hidden_dim,
        )

        # Value networks
        self.value_net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.target_encoder = copy.deepcopy(self.rl_encoder)
        self.target_value = copy.deepcopy(self.value_net)
        for p in self.target_encoder.parameters():
            p.requires_grad = False
        for p in self.target_value.parameters():
            p.requires_grad = False

        # ═══ Level 2: Orchestration ═══
        self.meta_learner = MetaLearner(latent_dim, action_dim, hidden_dim // 2, method="reptile")

        # ═══ Level 3: P-implicado (Implied Purpose) ═══
        self.purpose = PImplicado(
            module_names=["world_model", "curiosity", "policy", "value"],
        )

        # Replay buffer
        self.replay = ReplayBuffer()

        # State tracking
        self.total_steps = 0
        self.episode_rewards: list[float] = []
        self._ep_reward = 0.0

        # Base learning rates (modulated by P-implicado)
        self._base_wm_lr = 3e-4
        self._base_rl_lr = 1e-3

        # Optimizers
        self.wm_optimizer = torch.optim.Adam(
            list(self.world_model.parameters()) + list(self.curiosity.parameters()),
            lr=self._base_wm_lr,
        )
        self.rl_optimizer = torch.optim.Adam(
            list(self.rl_encoder.parameters()) +
            list(self.policy.weight_params()) +
            list(self.value_net.parameters()),
            lr=self._base_rl_lr,
        )
        self.arch_optimizer = torch.optim.Adam(
            self.policy.arch_params(), lr=1e-3, weight_decay=1e-4,
        )

        self.to(self.device)

    # ── Acting ────────────────────────────────────────────────

    def act(self, obs, explore=True):
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)
        obs = obs.to(self.device)

        with torch.no_grad():
            z = safe_tensor(self.rl_encoder(obs))
            q_values = safe_tensor(self.policy(z))

            if explore:
                # Epsilon modulated by P-implicado operating mode
                base_eps = max(0.05, 1.0 - self.total_steps / 50000)
                eps = base_eps * self.purpose.get_exploration_modifier()
                eps = min(eps, 1.0)  # cap at 1.0
                if random.random() < eps:
                    return random.randint(0, self.action_dim - 1)

            return q_values.argmax(-1).item()

    # ── Observing ─────────────────────────────────────────────

    def observe(self, obs, action, reward, next_obs, done):
        state = torch.tensor(obs, dtype=torch.float32, device=self.device)
        next_state = torch.tensor(next_obs, dtype=torch.float32, device=self.device)

        # Intrinsic reward (safe)
        with torch.no_grad():
            z = safe_tensor(self.world_model.encode(state.unsqueeze(0)))
            zn = safe_tensor(self.world_model.encode(next_state.unsqueeze(0)))
            act_oh = F.one_hot(torch.tensor(action), self.action_dim).float().unsqueeze(0).to(self.device)
            intrinsic = self.curiosity.intrinsic_reward(z, act_oh, zn)
            intrinsic = safe_tensor(intrinsic).item()

        # Record surprise in P-implicado
        self.purpose.record_surprise(abs(intrinsic))

        self.replay.push(Experience(
            state=state.cpu(), action=action, reward=reward,
            next_state=next_state.cpu(), done=done,
            intrinsic_reward=intrinsic,
        ))

        self._ep_reward += reward
        self.total_steps += 1

        if done:
            self.episode_rewards.append(self._ep_reward)
            self._ep_reward = 0.0
            # Record task diversity
            ep_reward_bucket = f"reward_{int(self._ep_reward // 10) * 10}"
            self.purpose.record_task_diversity(ep_reward_bucket)

    # ── Training ──────────────────────────────────────────────

    def train_step(self, batch_size=64):
        if len(self.replay) < batch_size * 2:
            return {"status": "collecting"}

        batch = self.replay.sample(batch_size)

        states = torch.stack([e.state for e in batch]).to(self.device)
        actions = torch.tensor([e.action for e in batch], dtype=torch.long, device=self.device)
        rewards = torch.tensor([e.reward for e in batch], dtype=torch.float32, device=self.device)
        next_states = torch.stack([e.next_state for e in batch]).to(self.device)
        dones = torch.tensor([e.done for e in batch], dtype=torch.float32, device=self.device)
        intrinsic = torch.tensor([e.intrinsic_reward for e in batch], dtype=torch.float32, device=self.device)

        total_rewards = rewards + self.curiosity_weight * safe_tensor(intrinsic)

        # ── Modulate learning rate based on P-implicado ──
        lr_mod = self.purpose.get_learning_rate_modifier()
        for pg in self.wm_optimizer.param_groups:
            pg['lr'] = self._base_wm_lr * lr_mod
        for pg in self.rl_optimizer.param_groups:
            pg['lr'] = self._base_rl_lr * lr_mod

        # ── 1. World Model Training ──
        act_oh = F.one_hot(actions, self.action_dim).float()
        self.wm_optimizer.zero_grad()
        wm_losses = self.world_model.compute_loss(states, act_oh, next_states, rewards)

        wm_loss = safe_tensor(wm_losses["total"])
        if torch.isfinite(wm_loss) and wm_loss.item() < 100:
            with torch.no_grad():
                z_cur = safe_tensor(self.world_model.encode(states))
                zn_cur = safe_tensor(self.world_model.encode(next_states))
            cur_loss = self.curiosity.compute_loss(z_cur, act_oh, zn_cur)
            cur_loss = safe_tensor(cur_loss)

            wm_total = wm_loss + cur_loss
            wm_total.backward()
            nn.utils.clip_grad_norm_(self.world_model.parameters(), 1.0)
            nn.utils.clip_grad_norm_(self.curiosity.parameters(), 1.0)
            self.wm_optimizer.step()
        else:
            wm_total = torch.tensor(0.0)
            cur_loss = torch.tensor(0.0)

        # Update P-implicado module health
        self.purpose.update_module("world_model", wm_loss.item() if torch.isfinite(wm_loss) else 10.0)
        self.purpose.update_module("curiosity", cur_loss.item() if torch.isfinite(cur_loss) else 10.0)

        # ── 2. RL Training (DQN) ──
        self.rl_optimizer.zero_grad()

        z = safe_tensor(self.rl_encoder(states))
        q_values = self.policy(z)
        current_q = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            zn = safe_tensor(self.target_encoder(next_states))
            target_q = self.target_value(zn).squeeze(-1)
            expected_q = total_rewards + self.gamma * target_q * (1 - dones)
            expected_q = safe_tensor(expected_q)

        rl_loss = F.smooth_l1_loss(safe_tensor(current_q), expected_q)
        v_loss = F.smooth_l1_loss(safe_tensor(self.value_net(z).squeeze(-1)), expected_q.detach())

        total_rl = rl_loss + v_loss
        if torch.isfinite(total_rl):
            total_rl.backward()
            nn.utils.clip_grad_norm_(self.rl_encoder.parameters(), 1.0)
            nn.utils.clip_grad_norm_(self.policy.weight_params(), 1.0)
            nn.utils.clip_grad_norm_(self.value_net.parameters(), 1.0)
            self.rl_optimizer.step()

        # Update P-implicado module health
        self.purpose.update_module("policy", rl_loss.item() if torch.isfinite(rl_loss) else 10.0)
        self.purpose.update_module("value", v_loss.item() if torch.isfinite(v_loss) else 10.0)

        # Soft update targets
        tau = 0.005
        for tp, p in zip(self.target_value.parameters(), self.value_net.parameters()):
            tp.data.copy_(tau * p.data + (1 - tau) * tp.data)
        for tp, p in zip(self.target_encoder.parameters(), self.rl_encoder.parameters()):
            tp.data.copy_(tau * p.data + (1 - tau) * tp.data)

        # ── 3. Compute P-implicado ──
        p_value = self.purpose.compute()
        goals = self.purpose.generate_goals()

        # Check if any goals are achieved
        if self.episode_rewards:
            recent_avg = sum(self.episode_rewards[-10:]) / min(10, len(self.episode_rewards))
            for g in list(self.purpose.active_goals):
                if "Improve policy" in g.description and rl_loss.item() < 0.5:
                    self.purpose.achieve_goal(g.description)
                if "Improve world_model" in g.description and wm_loss.item() < 1.0:
                    self.purpose.achieve_goal(g.description)

        return {
            "total": wm_total.item() + total_rl.item() if torch.isfinite(total_rl) else 0.0,
            "wm": wm_loss.item() if torch.isfinite(wm_loss) else float('nan'),
            "curiosity": cur_loss.item() if torch.isfinite(cur_loss) else float('nan'),
            "rl": rl_loss.item() if torch.isfinite(rl_loss) else float('nan'),
            "value": v_loss.item() if torch.isfinite(v_loss) else float('nan'),
            "q_mean": safe_tensor(current_q).mean().item(),
            "epsilon": max(0.05, 1.0 - self.total_steps / 50000),
            "steps": self.total_steps,
            # P-implicado metrics
            "p_implicado": p_value,
            "operating_mode": self.purpose.operating_mode.name,
            "active_goals": len(self.purpose.active_goals),
            "achieved_goals": len(self.purpose.achieved_goals),
            "emergent_score": self.purpose.emergent_score,
        }

    # ── Architecture Evolution ────────────────────────────────

    def evolve_architecture(self, batch_size=64):
        if len(self.replay) < batch_size * 2:
            return

        batch = self.replay.sample(batch_size)
        states = torch.stack([e.state for e in batch]).to(self.device)
        actions = torch.tensor([e.action for e in batch], dtype=torch.long, device=self.device)
        rewards = torch.tensor([e.reward for e in batch], dtype=torch.float32, device=self.device)

        self.arch_optimizer.zero_grad()

        z = safe_tensor(self.rl_encoder(states))
        logits = self.policy(z)

        log_probs = F.log_softmax(logits, -1)
        selected = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)
        arch_loss = -(selected * rewards).mean()

        # Entropy bonus
        entropy = 0.0
        for cell in self.policy.cells:
            for edge in cell.edges.values():
                p = F.softmax(edge.alpha, dim=0)
                entropy += -(p * p.log().clamp(min=-10)).sum()
        entropy_bonus = -0.1 * entropy

        total = arch_loss + entropy_bonus + 0.001 * self.policy.complexity_cost()
        if torch.isfinite(total):
            total.backward()
            nn.utils.clip_grad_norm_(self.policy.arch_params(), 0.5)
            self.arch_optimizer.step()

    # ── Dreaming (World Model imagination) ────────────────────

    def dream(self, initial_obs, n_steps=10):
        obs = initial_obs.unsqueeze(0).to(self.device) if initial_obs.dim() == 1 else initial_obs.to(self.device)
        z = safe_tensor(self.world_model.encode(obs))
        h = torch.zeros(1, self.world_model.hidden_dim, device=self.device)
        imagined = []
        for _ in range(n_steps):
            logits = self.policy(safe_tensor(self.rl_encoder(self.world_model.decoder(z))))
            action_idx = logits.argmax(-1).item()
            a = F.one_hot(torch.tensor(action_idx), self.action_dim).float().unsqueeze(0).to(self.device)
            out = self.world_model.rssm(z, a, h)
            z, h = safe_tensor(out["z_pred"]), out["h"]
            r = self.world_model.reward_pred(z).item()
            imagined.append({"action": action_idx, "reward": r})
        return {"steps": imagined, "total_reward": sum(s["reward"] for s in imagined)}

    # ── Status ────────────────────────────────────────────────

    def get_status(self):
        recent = self.episode_rewards[-100:] if self.episode_rewards else [0]
        p_status = self.purpose.get_status()
        return {
            "total_steps": self.total_steps,
            "episodes": len(self.episode_rewards),
            "recent_reward": sum(recent) / len(recent),
            "best_reward": max(self.episode_rewards) if self.episode_rewards else 0,
            "replay_size": len(self.replay),
            "epsilon": max(0.05, 1.0 - self.total_steps / 50000),
            "architecture": self.policy.architecture_description(),
            "curiosity": self.curiosity.exploration_progress(),
            "meta_learning": self.meta_learner.learning_progress(),
            "params": sum(p.numel() for p in self.parameters()),
            # P-implicado
            "p_implicado": p_status,
        }

    def save(self, path):
        torch.save({
            "state_dict": self.state_dict(),
            "steps": self.total_steps,
            "rewards": self.episode_rewards,
            "p_history": self.purpose.p_history,
            "emergent_score": self.purpose.emergent_score,
        }, path)

    def load(self, path):
        ck = torch.load(path, map_location=self.device, weights_only=False)
        self.load_state_dict(ck["state_dict"])
        self.total_steps = ck.get("steps", 0)
        self.episode_rewards = ck.get("rewards", [])
        self.purpose.p_history = ck.get("p_history", [])
        self.purpose.emergent_score = ck.get("emergent_score", 0.0)
