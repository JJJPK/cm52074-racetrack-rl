"""
Family 2: On-Policy Continuous Actor-Critic Methods (Member 3 & Member 4)
CM52074: Reinforcement Learning 1 — Function-Approximated RL Project

From-scratch PyTorch implementation supporting:
1. Advantage Actor-Critic (A2C) with Generalized Advantage Estimation (GAE-lambda) [Member 3]
2. PPO-Clip with Clipped Gaussian Policy (Schulman et al., 2017) [Member 3]
3. PPO-Clip with Bounded Beta Policy + EMA Action Smoothing (Chou et al., 2017) [Member 4]
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from networks.backbones import BetaActorCritic, GaussianActorCritic


class RolloutBuffer:
    """Stores on-policy trajectories and computes GAE(gamma, lambda) advantages."""

    def __init__(self):
        self.clear()

    def clear(self) -> None:
        self.obs: List[np.ndarray] = []
        self.raw_actions: List[np.ndarray] = []
        self.log_probs: List[float] = []
        self.rewards: List[float] = []
        self.dones: List[float] = []
        self.values: List[float] = []

    def add(
        self,
        obs: np.ndarray,
        raw_action: np.ndarray,
        log_prob: float,
        reward: float,
        done: bool,
        value: float,
    ) -> None:
        self.obs.append(obs.copy())
        self.raw_actions.append(raw_action.copy())
        self.log_probs.append(float(log_prob))
        self.rewards.append(float(reward))
        self.dones.append(float(done))
        self.values.append(float(value))

    def compute_returns_and_advantages(
        self,
        last_value: float,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ) -> Tuple[np.ndarray, np.ndarray]:
        n = len(self.rewards)
        advantages = np.zeros(n, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(n)):
            next_non_terminal = 1.0 - self.dones[t]
            next_val = last_value if t == n - 1 else self.values[t + 1]
            delta = self.rewards[t] + gamma * next_val * next_non_terminal - self.values[t]
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
            advantages[t] = last_gae
        returns = advantages + np.asarray(self.values, dtype=np.float32)
        return returns, advantages


class OnPolicyActorCriticAgent:
    """
    Unified On-Policy Continuous Control Agent supporting:
    - `algo="a2c"` (single epoch, unclipped policy gradient with GAE)
    - `algo="ppo_gaussian"` (multi-epoch clipped surrogate with Clipped Gaussian policy)
    - `algo="ppo_beta"` (multi-epoch clipped surrogate with Bounded Beta policy & EMA smoothing)
    """

    def __init__(
        self,
        obs_shape: Tuple[int, ...],
        action_dim: int = 3,
        algo: str = "ppo_gaussian",  # "a2c", "ppo_gaussian", "ppo_beta"
        hidden_dim: int = 128,
        lr: float = 4e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        ppo_epochs: int = 8,
        minibatch_size: int = 128,
        vf_coef: float = 0.5,
        ent_coef: float = 0.01,
        action_smoothing_alpha: float = 1.0,  # 1.0 = no smoothing; <1.0 = EMA low-pass filter
        device: str = "cpu",
    ):
        assert algo in ("a2c", "ppo_gaussian", "ppo_beta"), f"Unknown algo: {algo}"
        self.obs_shape = obs_shape
        self.action_dim = action_dim
        self.algo = algo
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.ppo_epochs = 1 if algo == "a2c" else ppo_epochs
        self.minibatch_size = minibatch_size
        self.vf_coef = vf_coef
        self.ent_coef = ent_coef
        self.smoothing_alpha = float(action_smoothing_alpha)
        self.device = torch.device(device)

        if algo == "ppo_beta":
            self.ac = BetaActorCritic(obs_shape, action_dim, hidden_dim).to(self.device)
        else:
            self.ac = GaussianActorCritic(obs_shape, action_dim, hidden_dim).to(self.device)

        self.optimizer = torch.optim.Adam(self.ac.parameters(), lr=lr)
        self.rollout = RolloutBuffer()
        self.prev_smoothed_action = np.array([0.0, 0.4, 0.0], dtype=np.float32)

    def reset_episode_filter(self) -> None:
        self.prev_smoothed_action = np.array([0.0, 0.4, 0.0], dtype=np.float32)

    def select_action(
        self,
        obs: np.ndarray,
        deterministic: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, float, float]:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            env_action_t, raw_action_t, log_prob_t, value_t = self.ac.act(
                obs_t, deterministic=deterministic
            )
        env_action = env_action_t.squeeze(0).cpu().numpy()
        raw_action = raw_action_t.squeeze(0).cpu().numpy()

        # Optional EMA low-pass action smoothing filter (Member 4 refinement)
        if self.smoothing_alpha < 1.0:
            env_action = (
                self.smoothing_alpha * env_action
                + (1.0 - self.smoothing_alpha) * self.prev_smoothed_action
            )
            self.prev_smoothed_action = env_action.copy()

        return (
            env_action.astype(np.float32),
            raw_action.astype(np.float32),
            float(log_prob_t.item()),
            float(value_t.item()),
        )

    def evaluate_value(self, obs: np.ndarray) -> float:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            _, val = self.ac.get_dist_and_value(obs_t)
        return float(val.item())

    def update(self, last_obs: np.ndarray, last_done: bool) -> Dict[str, float]:
        if len(self.rollout.rewards) == 0:
            return {}

        last_val = 0.0 if last_done else self.evaluate_value(last_obs)
        returns, advantages = self.rollout.compute_returns_and_advantages(
            last_val, self.gamma, self.gae_lambda
        )

        obs_t = torch.as_tensor(np.array(self.rollout.obs), dtype=torch.float32, device=self.device)
        raw_acts_t = torch.as_tensor(
            np.array(self.rollout.raw_actions), dtype=torch.float32, device=self.device
        )
        old_log_probs_t = torch.as_tensor(
            np.array(self.rollout.log_probs), dtype=torch.float32, device=self.device
        )
        returns_t = torch.as_tensor(returns, dtype=torch.float32, device=self.device)
        adv_t = torch.as_tensor(advantages, dtype=torch.float32, device=self.device)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        n_samples = obs_t.shape[0]
        policy_losses, value_losses, entropies, clip_fracs = [], [], [], []

        for _ in range(self.ppo_epochs):
            perm = torch.randperm(n_samples, device=self.device)
            batch_step = n_samples if self.algo == "a2c" else min(self.minibatch_size, n_samples)

            for start in range(0, n_samples, batch_step):
                mb_idx = perm[start : start + batch_step]
                mb_obs = obs_t[mb_idx]
                mb_acts = raw_acts_t[mb_idx]
                mb_old_lp = old_log_probs_t[mb_idx]
                mb_ret = returns_t[mb_idx]
                mb_adv = adv_t[mb_idx]

                dist, values = self.ac.get_dist_and_value(mb_obs)
                new_lp = dist.log_prob(mb_acts).sum(dim=-1)
                entropy = dist.entropy().sum(dim=-1).mean()

                if self.algo == "a2c":
                    pg_loss = -(new_lp * mb_adv).mean()
                    clip_frac = 0.0
                else:
                    ratio = torch.exp(new_lp - mb_old_lp)
                    surr1 = ratio * mb_adv
                    surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * mb_adv
                    pg_loss = -torch.min(surr1, surr2).mean()
                    clip_frac = float(((ratio - 1.0).abs() > self.clip_eps).float().mean().item())

                v_loss = F.mse_loss(values, mb_ret)
                loss = pg_loss + self.vf_coef * v_loss - self.ent_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.ac.parameters(), max_norm=0.5)
                self.optimizer.step()

                policy_losses.append(float(pg_loss.item()))
                value_losses.append(float(v_loss.item()))
                entropies.append(float(entropy.item()))
                clip_fracs.append(clip_frac)

        self.rollout.clear()
        return {
            "policy_loss": float(np.mean(policy_losses)),
            "value_loss": float(np.mean(value_losses)),
            "entropy": float(np.mean(entropies)),
            "clip_fraction": float(np.mean(clip_fracs)),
        }
