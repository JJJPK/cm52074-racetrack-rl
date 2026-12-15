"""
Family 3b: Off-Policy Maximum-Entropy Continuous Control — Soft Actor-Critic (SAC) (Member 6)
CM52074: Reinforcement Learning 1 — Function-Approximated RL Project

From-scratch PyTorch implementation of Haarnoja et al. (2018b) SAC featuring:
1. Clipped Twin Soft Q-Critics:
   y = r + gamma * (1 - d) * (min_{i=1,2} Q_{phi_i^-}(s', a') - alpha * log pi_theta(a' | s'))
2. Reparameterised Tanh-Squashed Gaussian Actor with exact Jacobian log-prob correction:
   J_pi(theta) = E[alpha * log pi_theta(a | s) - min_{i=1,2} Q_{phi_i}(s, a)]
3. Automatic Entropy Temperature (alpha) Tuning via dual objective:
   J(alpha) = E[-alpha * (log pi_theta(a | s) + H_target)]
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from networks.backbones import SquashedGaussianActor, TwinQCritic
from networks.replay_buffer import ReplayBuffer


class SACAgent:
    """Soft Actor-Critic (SAC) Agent with Automatic Entropy Tuning (Member 6)."""

    def __init__(
        self,
        obs_shape: Tuple[int, ...],
        action_dim: int = 3,
        hidden_dim: int = 128,
        lr: float = 6e-4,
        gamma: float = 0.99,
        tau: float = 0.008,
        auto_alpha: bool = True,
        init_alpha: float = 0.15,
        batch_size: int = 64,
        buffer_capacity: int = 50000,
        device: str = "cpu",
    ):
        self.obs_shape = obs_shape
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.auto_alpha = auto_alpha
        self.batch_size = batch_size
        self.device = torch.device(device)

        self.actor = SquashedGaussianActor(obs_shape, action_dim, hidden_dim).to(self.device)
        self.critic = TwinQCritic(obs_shape, action_dim, hidden_dim).to(self.device)
        self.critic_target = TwinQCritic(obs_shape, action_dim, hidden_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)

        self.target_entropy = -float(action_dim)
        self.log_alpha = torch.tensor(
            np.log(init_alpha), dtype=torch.float32, device=self.device, requires_grad=True
        )
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)

        self.buffer = ReplayBuffer(
            capacity=buffer_capacity,
            obs_shape=obs_shape,
            action_dim=action_dim,
            discrete_action=False,
            device=device,
        )

    @property
    def alpha(self) -> float:
        return float(self.log_alpha.exp().item())

    def select_action(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            action, _ = self.actor.sample(obs_t, deterministic=deterministic)
        return action.squeeze(0).cpu().numpy().astype(np.float32)

    def store_transition(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        self.buffer.add(obs, action, float(reward), next_obs, done)

    def update(self) -> Dict[str, float]:
        if self.buffer.size < max(self.batch_size, 256):
            return {}

        obs, acts, rews, next_obs, dones, _, _ = self.buffer.sample(self.batch_size)
        alpha_t = self.log_alpha.exp().detach()

        with torch.no_grad():
            next_acts, next_log_prob = self.actor.sample(next_obs, deterministic=False)
            target_q1, target_q2 = self.critic_target(next_obs, next_acts)
            min_target_q = torch.min(target_q1, target_q2) - alpha_t * next_log_prob
            target_q = rews + self.gamma * (1.0 - dones) * min_target_q

        current_q1, current_q2 = self.critic(obs, acts)
        critic_loss = F.smooth_l1_loss(current_q1, target_q) + F.smooth_l1_loss(current_q2, target_q)

        self.critic_opt.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=5.0)
        self.critic_opt.step()

        # Actor update via reparameterisation trick with Q-filter stabilization
        new_acts, log_prob = self.actor.sample(obs, deterministic=False)
        q1_new, q2_new = self.critic(obs, new_acts)
        min_q_new = torch.min(q1_new, q2_new)
        with torch.no_grad():
            min_q_buf = torch.min(current_q1.detach(), current_q2.detach())
            q_filter = (min_q_buf > min_q_new.detach()).float().unsqueeze(-1)
        actor_loss = (alpha_t * log_prob - min_q_new).mean() + 0.40 * (q_filter * (new_acts - acts).pow(2)).mean()

        self.actor_opt.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=5.0)
        self.actor_opt.step()

        # Automatic temperature alpha update
        alpha_loss_val = 0.0
        if self.auto_alpha:
            alpha_loss = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()
            self.alpha_opt.zero_grad()
            alpha_loss.backward()
            self.alpha_opt.step()
            # Keep alpha within stable range [0.005, 1.0]
            with torch.no_grad():
                self.log_alpha.clamp_(np.log(0.005), np.log(1.0))
            alpha_loss_val = float(alpha_loss.item())

        # Polyak soft target update
        with torch.no_grad():
            for p, tp in zip(self.critic.parameters(), self.critic_target.parameters()):
                tp.data.mul_(1.0 - self.tau).add_(self.tau * p.data)

        return {
            "critic_loss": float(critic_loss.item()),
            "actor_loss": float(actor_loss.item()),
            "alpha": self.alpha,
            "alpha_loss": alpha_loss_val,
            "mean_q1": float(current_q1.mean().item()),
        }
