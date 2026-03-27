"""Train the Neural AGI Core v3 with P-implicado.

Usage:
    python3 -m flux.neural.train --env CartPole-v1 --episodes 5000
    python3 -m flux.neural.train --env LunarLander-v3 --episodes 10000
"""

from __future__ import annotations

import argparse
import json
import time
import numpy as np
import torch
import gymnasium as gym

from flux.neural.core import NeuralAGICore


def train(env_name="CartPole-v1", episodes=5000, train_every=1,
          evolve_every=200, log_every=50, save_path="flux_brain.pt"):
    env = gym.make(env_name)
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n if hasattr(env.action_space, 'n') else 4

    device = "mps" if torch.backends.mps.is_available() else "cpu"

    core = NeuralAGICore(
        obs_dim=obs_dim, action_dim=action_dim,
        latent_dim=64, hidden_dim=128, mem_slots=32,
        mem_width=32, n_read_heads=2,
        curiosity_weight=0.3, gamma=0.99, device=device,
    )

    params = sum(p.numel() for p in core.parameters())
    print(f"Device: {device} | Env: {env_name} (obs={obs_dim}, act={action_dim})")
    print(f"Parameters: {params:,}")
    print(f"Architecture: 3-Level (Base → Orchestration → P-implicado)")
    print()

    best_reward = float("-inf")
    rewards = []
    t0 = time.time()
    metrics = {}

    for ep in range(episodes):
        obs, _ = env.reset()
        done = False
        ep_reward = 0

        while not done:
            action = core.act(torch.tensor(obs, dtype=torch.float32))
            next_obs, reward, term, trunc, _ = env.step(action)
            done = term or trunc
            core.observe(obs, action, reward, next_obs, done)
            obs = next_obs
            ep_reward += reward

        rewards.append(ep_reward)

        # Train
        if ep % train_every == 0 and len(core.replay) > 128:
            metrics = core.train_step(batch_size=64)

        # Evolve architecture
        if ep % evolve_every == 0 and ep > 0:
            core.evolve_architecture(batch_size=64)

        # Logging
        if ep % log_every == 0:
            recent = rewards[-log_every:] if len(rewards) >= log_every else rewards
            avg = np.mean(recent)
            elapsed = time.time() - t0

            # Architecture ops
            arch = core.policy.architecture_description()
            ops = set()
            for cell in arch.values():
                for edge in cell.values():
                    ops.add(edge["op"])

            # P-implicado status
            p_val = metrics.get("p_implicado", 0)
            mode = metrics.get("operating_mode", "?")
            goals_a = metrics.get("active_goals", 0)
            goals_d = metrics.get("achieved_goals", 0)
            emerge = metrics.get("emergent_score", 0)
            q_mean = metrics.get("q_mean", float('nan'))

            mode_icon = "🟢" if mode == "PARASYMPATHETIC" else "🔴"

            print(
                f"[Ep {ep:5d}] "
                f"avg={avg:7.1f} best={best_reward:7.1f} "
                f"q={q_mean:6.2f} "
                f"P={p_val:6.2f} {mode_icon}{mode[:5]} "
                f"goals={goals_d}/{goals_a+goals_d} "
                f"emerge={emerge:5.1f} "
                f"ops={ops} "
                f"t={elapsed:.0f}s"
            )

            if avg > best_reward:
                best_reward = avg
                core.save(save_path)
                print(f"  -> New best! Saved.")

    # Final report
    print(f"\n{'='*60}")
    print("FINAL ARCHITECTURE")
    print(json.dumps(core.policy.architecture_description(), indent=2))

    print(f"\nP-IMPLICADO STATUS")
    print(json.dumps(core.purpose.get_status(), indent=2))

    print(f"\nCURIOSITY PROGRESS")
    print(json.dumps(core.curiosity.exploration_progress(), indent=2))

    print(f"\nBest avg reward: {best_reward:.1f}")
    print(f"Total steps: {core.total_steps:,}")
    print(f"Time: {time.time()-t0:.0f}s")
    env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="CartPole-v1")
    p.add_argument("--episodes", type=int, default=5000)
    p.add_argument("--train-every", type=int, default=1)
    p.add_argument("--evolve-every", type=int, default=200)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--save", default="flux_brain.pt")
    args = p.parse_args()
    train(args.env, args.episodes, args.train_every, args.evolve_every, args.log_every, args.save)
