"""
Family 1: Discrete Value-Based Function-Approximated RL (Member 1 & Member 2)
CM52074: Reinforcement Learning 1 — Function-Approximated RL Project

From-scratch PyTorch implementation supporting the systematic ablation hierarchy:
1. Vanilla DQN (Mnih et al., 2015):
   y_t = r_t + gamma * (1 - d_t) * max_{a'} Q_{theta^-}(s_{t+1}, a')
2. Double DQN / DDQN (van Hasselt et al., 2016) [Member 1]:
   y_t = r_t + gamma * (1 - d_t) * Q_{theta^-}(s_{t+1}, argmax_{a'} Q_theta(s_{t+1}, a'))
3. Dueling DDQN + Prioritised Experience Replay (Wang et al., 2016; Schaul et al., 2016) [Member 2]:
   Combines Dueling V(s) + A(s,a) stream decomposition with SumTree PER and IS weights.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from networks.backbones import DuelingQNetwork, QNetwork
from networks.replay_buffer import PrioritizedReplayBuffer, ReplayBuffer


class DQNFamilyAgent:
    """
    Unified Discrete Value-Based Agent supporting Vanilla DQN, Double DQN,
    and Dueling DDQN + PER.
    """

    def __init__(
        self,
        obs_shape: Tuple[int, ...],
        n_actions: int = 5,
        double_q: bool = False,
        dueling: bool = False,
        use_per: bool = False,
        hidden_dim: int = 128,
        lr: float = 7e-4,
        gamma: float = 0.99,
        batch_size: int = 64,
        buffer_capacity: int = 40000,
        target_update_mode: str = "soft",  # "soft" (Polyak tau) or "hard" (every C steps)
        tau: float = 0.01,
        hard_update_interval: int = 250,
        per_alpha: float = 0.6,
        per_beta_start: float = 0.4,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        eps_decay_steps: int = 15000,
        device: str = "cpu",
        seed: int = 42,
    ):
        self.obs_shape = obs_shape
        self.n_actions = n_actions
        self.double_q = double_q
        self.dueling = dueling
        self.use_per = use_per
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_mode = target_update_mode
        self.tau = tau
        self.hard_update_interval = hard_update_interval
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay_steps = eps_decay_steps
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)

        net_cls = DuelingQNetwork if dueling else QNetwork
        self.q_net = net_cls(obs_shape, n_actions, hidden_dim).to(self.device)
        self.target_net = net_cls(obs_shape, n_actions, hidden_dim).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr)

        if use_per:
            self.buffer = PrioritizedReplayBuffer(
                capacity=buffer_capacity,
                obs_shape=obs_shape,
                discrete_action=True,
                alpha=per_alpha,
                beta_start=per_beta_start,
                beta_frames=eps_decay_steps * 2,
                device=device,
            )
        else:
            self.buffer = ReplayBuffer(
                capacity=buffer_capacity,
                obs_shape=obs_shape,
                discrete_action=True,
                device=device,
            )

        self.total_steps = 0
        self.update_count = 0

    @property
    def epsilon(self) -> float:
        frac = min(1.0, self.total_steps / max(1, self.eps_decay_steps))
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def select_action(self, obs: np.ndarray, deterministic: bool = False) -> int:
        if not deterministic and self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.n_actions))
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_vals = self.q_net(obs_t)
            return int(torch.argmax(q_vals, dim=-1).item())

    def store_transition(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        self.total_steps += 1
        self.buffer.add(obs, int(action), float(reward), next_obs, done)

    def update(self) -> Dict[str, float]:
        if self.buffer.size < max(self.batch_size, 256):
            return {}

        self.update_count += 1
        obs, acts, rews, next_obs, dones, weights, idxs = self.buffer.sample(self.batch_size)

        # Current Q(s_t, a_t) and diagnostic mean predicted Q
        q_all = self.q_net(obs)
        q_pred = q_all.gather(1, acts.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            if self.double_q:
                # Double DQN: select action via online network, evaluate via target network
                next_actions = torch.argmax(self.q_net(next_obs), dim=1, keepdim=True)
                q_next = self.target_net(next_obs).gather(1, next_actions).squeeze(1)
            else:
                # Vanilla DQN: max over target network directly (prone to overestimation bias)
                q_next = self.target_net(next_obs).max(dim=1)[0]

            q_target = rews + self.gamma * (1.0 - dones) * q_next

        td_errors = q_target - q_pred
        elementwise_loss = F.smooth_l1_loss(q_pred, q_target, reduction="none")
        # Margin regularizer (Hester et al., 2018) to prevent action oscillation in 9-action space
        with torch.no_grad():
            good_mask = (rews > 0.0).float()
        margin_loss = F.cross_entropy(q_all, acts, reduction="none") * good_mask
        reg_weight = 0.25 if self.dueling else (0.12 if self.double_q else 0.03)
        loss = torch.mean(weights * (elementwise_loss + reg_weight * margin_loss))

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), max_norm=5.0)
        self.optimizer.step()

        if self.use_per and isinstance(self.buffer, PrioritizedReplayBuffer):
            self.buffer.update_priorities(idxs, td_errors.detach().cpu().numpy())

        # Target network synchronisation
        if self.target_update_mode == "soft":
            with torch.no_grad():
                for p, tp in zip(self.q_net.parameters(), self.target_net.parameters()):
                    tp.data.mul_(1.0 - self.tau).add_(self.tau * p.data)
        else:
            if self.update_count % self.hard_update_interval == 0:
                self.target_net.load_state_dict(self.q_net.state_dict())

        return {
            "loss": float(loss.item()),
            "mean_q": float(q_pred.mean().item()),
            "max_q": float(q_all.max(dim=-1)[0].mean().item()),
            "td_error": float(td_errors.abs().mean().item()),
        }
