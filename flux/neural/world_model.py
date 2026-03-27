"""World Model — learns to predict environment dynamics in latent space.

Based on Ha & Schmidhuber "World Models" + Hafner "DreamerV3".
Encodes observations into latent vectors (VAE), learns dynamics (RSSM),
and can "dream" — predict futures without acting.

NOT an LLM predicting text. A neural network learning continuous dynamics.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class VAEEncoder(nn.Module):
    def __init__(self, obs_dim: int, latent_dim: int = 64, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        )
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.logvar = nn.Linear(hidden_dim, latent_dim)

    def forward(self, obs: torch.Tensor):
        h = self.net(obs)
        mu, logvar = self.mu(h), self.logvar(h)
        logvar = logvar.clamp(-10, 10)
        std = torch.exp(0.5 * logvar)
        z = mu + std * torch.randn_like(std)
        return z, mu, logvar


class VAEDecoder(nn.Module):
    def __init__(self, latent_dim: int = 64, obs_dim: int = 64, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, obs_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class RSSM(nn.Module):
    """Recurrent State-Space Model — learns dynamics in latent space."""

    def __init__(self, latent_dim: int = 64, action_dim: int = 4, hidden_dim: int = 256):
        super().__init__()
        self.gru = nn.GRUCell(latent_dim + action_dim, hidden_dim)
        self.prior_mu = nn.Linear(hidden_dim, latent_dim)
        self.prior_logvar = nn.Linear(hidden_dim, latent_dim)
        self.hidden_dim = hidden_dim

    def forward(self, z, action, h, next_z=None):
        x = torch.cat([z, action], dim=-1)
        h_next = self.gru(x, h)
        prior_mu = self.prior_mu(h_next)
        prior_logvar = self.prior_logvar(h_next)
        std = torch.exp(0.5 * prior_logvar)
        z_pred = prior_mu + std * torch.randn_like(std)
        return {"h": h_next, "z_pred": z_pred, "prior_mu": prior_mu, "prior_logvar": prior_logvar}


class RewardPredictor(nn.Module):
    def __init__(self, latent_dim: int = 64, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z).squeeze(-1)


class WorldModel(nn.Module):
    """Complete world model: encode, predict dynamics, predict rewards.

    Usage:
        wm = WorldModel(obs_dim=8, action_dim=2)
        loss = wm.compute_loss(obs, actions, next_obs, rewards)
        futures = wm.dream(initial_obs, action_sequence)
    """

    def __init__(self, obs_dim=8, action_dim=2, latent_dim=64, hidden_dim=256):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.encoder = VAEEncoder(obs_dim, latent_dim, hidden_dim)
        self.decoder = VAEDecoder(latent_dim, obs_dim, hidden_dim)
        self.rssm = RSSM(latent_dim, action_dim, hidden_dim)
        self.reward_pred = RewardPredictor(latent_dim)

    def compute_loss(self, obs, actions, next_obs, rewards, kl_weight=0.1):
        B = obs.shape[0]
        z, mu, logvar = self.encoder(obs)
        z_next, _, _ = self.encoder(next_obs)
        recon_loss = F.mse_loss(self.decoder(z), obs)
        h = torch.zeros(B, self.hidden_dim, device=obs.device)
        rssm_out = self.rssm(z, actions, h)
        dynamics_loss = F.mse_loss(rssm_out["z_pred"], z_next.detach())
        logvar_clamped = logvar.clamp(-10, 10)
        kl_loss = -0.5 * torch.mean(1 + logvar_clamped - mu.pow(2) - logvar_clamped.exp())
        reward_loss = F.mse_loss(self.reward_pred(z_next), rewards)
        total = recon_loss + dynamics_loss + reward_loss + kl_weight * kl_loss
        return {"total": total, "reconstruction": recon_loss, "dynamics": dynamics_loss, "reward": reward_loss, "kl": kl_loss}

    def dream(self, initial_obs, action_sequence):
        B, T = initial_obs.shape[0], action_sequence.shape[1]
        z, _, _ = self.encoder(initial_obs)
        h = torch.zeros(B, self.hidden_dim, device=initial_obs.device)
        pred_obs, pred_rewards = [], []
        for t in range(T):
            out = self.rssm(z, action_sequence[:, t], h)
            z, h = out["z_pred"], out["h"]
            pred_obs.append(self.decoder(z))
            pred_rewards.append(self.reward_pred(z))
        return {"observations": torch.stack(pred_obs, 1), "rewards": torch.stack(pred_rewards, 1)}

    def encode(self, obs):
        z, _, _ = self.encoder(obs)
        return z
