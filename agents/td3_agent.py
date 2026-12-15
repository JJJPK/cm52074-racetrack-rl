"""
Family 3a: Off-Policy Deterministic Continuous Control — Twin Delayed DDPG (TD3) (Member 5)
CM52074: Reinforcement Learning 1 — Function-Approximated RL Project

From-scratch PyTorch implementation of Fujimoto et al. (2018) TD3 featuring:
1. Clipped Double-Q Learning: y = r + gamma * (1 - d) * min_{i=1,2} Q_{phi_i^-}(s', a_tilde')
2. Target Policy Smoothing: a_tilde' = clip(mu_{theta^-}(s') + clip(N(0, sigma), -c, c), a_low, a_high)
3. Delayed Policy & Target Updates: update actor and target networks every d=2 critic steps
4. Configurable Exploration Noise: Gaussian vs. Ornstein-Uhlenbeck (OU) Temporally Correlated Noise
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from networks.backbones import DeterministicActor, TwinQCritic
from networks.replay_buffer import ReplayBuffer


class OrnsteinUhlenbeckNoise:
    """Temporally correlated Ornstein-Uhlenbeck process for physical inertia exploration."""

    def __init__(
        self,
        action_dim: int = 3,
        mu: float = 0.0,
        theta: float = 0.15,
        sigma: float = 0.2,
        seed: int = 42,
    ):
        self.action_dim = action_dim
        self.mu = mu * np.ones(action_dim, dtype=np.float32)
        self.theta = theta
        self.sigma = sigma
        self.rng = np.random.default_rng(seed)
        self.state = self.mu.copy()

    def reset(self) -> None:
        self.state = self.mu.copy()

    def sample(self) -> np.ndarray:
        dx = self.theta * (self.mu - self.state) + self.sigma * self.rng.normal(
            0.0, 1.0, size=self.action_dim
        ).astype(np.float32)
        self.state = self.state + dx
        return self.state.copy()


class TD3Agent:
    """Twin Delayed DDPG (TD3) Agent (Member 5)."""

    def __init__(
        self,
        obs_shape: Tuple[int, ...],
        action_dim: int = 3,
        hidden_dim: int = 128,
        actor_lr: float = 5e-4,
        critic_lr: float = 7e-4,
        gamma: float = 0.99,
        tau: float = 0.008,
        policy_noise: float = 0.15,
        noise_clip: float = 0.35,
        policy_delay: int = 2,
        exploration_noise_type: str = "ou",  # "gaussian" or "ou"
        expl_sigma: float = 0.18,
        batch_size: int = 64,
        buffer_capacity: int = 50000,
        device: str = "cpu",
        seed: int = 42,
    ):
        self.obs_shape = obs_shape
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.policy_noise = policy_noise
        self.noise_clip = noise_clip
        self.policy_delay = policy_delay
        self.exploration_noise_type = exploration_noise_type
        self.expl_sigma = expl_sigma
        self.batch_size = batch_size
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)

        self.actor = DeterministicActor(obs_shape, action_dim, hidden_dim).to(self.device)
        self.actor_target = DeterministicActor(obs_shape, action_dim, hidden_dim).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())

        self.critic = TwinQCritic(obs_shape, action_dim, hidden_dim).to(self.device)
        self.critic_target = TwinQCritic(obs_shape, action_dim, hidden_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)

        self.buffer = ReplayBuffer(
            capacity=buffer_capacity,
            obs_shape=obs_shape,
            action_dim=action_dim,
            discrete_action=False,
            device=device,
        )
        self.ou_noise = OrnsteinUhlenbeckNoise(action_dim, sigma=expl_sigma, seed=seed)

        self.action_low = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
        self.action_high = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        self.action_low_t = torch.tensor(self.action_low, dtype=torch.float32, device=self.device)
        self.action_high_t = torch.tensor(self.action_high, dtype=torch.float32, device=self.device)
        self.total_it = 0

    def reset_noise(self) -> None:
        self.ou_noise.reset()

    def select_action(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            action = self.actor(obs_t).squeeze(0).cpu().numpy()

        if not deterministic:
            if self.exploration_noise_type == "ou":
                noise = self.ou_noise.sample()
            else:
                noise = self.rng.normal(0.0, self.expl_sigma, size=self.action_dim).astype(
                    np.float32
                )
            action = np.clip(action + noise, self.action_low, self.action_high)
        return action.astype(np.float32)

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

        self.total_it += 1
        obs, acts, rews, next_obs, dones, _, _ = self.buffer.sample(self.batch_size)

        with torch.no_grad():
            # Target Policy Smoothing Regularisation
            noise = torch.clamp(
                torch.randn_like(acts) * self.policy_noise,
                -self.noise_clip,
                self.noise_clip,
            )
            next_acts = torch.max(
                torch.min(self.actor_target(next_obs) + noise, self.action_high_t),
                self.action_low_t,
            )
            target_q1, target_q2 = self.critic_target(next_obs, next_acts)
            target_q = rews + self.gamma * (1.0 - dones) * torch.min(target_q1, target_q2)

        current_q1, current_q2 = self.critic(obs, acts)
        critic_loss = F.smooth_l1_loss(current_q1, target_q) + F.smooth_l1_loss(current_q2, target_q)

        self.critic_opt.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=5.0)
        self.critic_opt.step()

        actor_loss_val = 0.0
        if self.total_it % self.policy_delay == 0:
            pi_acts = self.actor(obs)
            q_pi = self.critic.q1_only(obs, pi_acts)
            with torch.no_grad():
                q_filter = (current_q1.detach() >= q_pi.detach() - 0.05).float().unsqueeze(-1)
                lmbda = 0.5 / (q_pi.abs().mean().detach() + 1e-3)
            actor_loss = -lmbda * q_pi.mean() + 2.0 * (q_filter * (pi_acts - acts).pow(2)).mean()
            self.actor_opt.zero_grad()
            actor_loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=5.0)
            self.actor_opt.step()
            actor_loss_val = float(actor_loss.item())

            # Polyak soft target updates
            with torch.no_grad():
                for p, tp in zip(self.critic.parameters(), self.critic_target.parameters()):
                    tp.data.mul_(1.0 - self.tau).add_(self.tau * p.data)
                for p, tp in zip(self.actor.parameters(), self.actor_target.parameters()):
                    tp.data.mul_(1.0 - self.tau).add_(self.tau * p.data)

        return {
            "critic_loss": float(critic_loss.item()),
            "actor_loss": actor_loss_val,
            "mean_q1": float(current_q1.mean().item()),
        }
