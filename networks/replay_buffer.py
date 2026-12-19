"""
Experience Replay Buffers: Uniform & SumTree Prioritised Experience Replay (Member 2)
CM52074: Reinforcement Learning 1 — Function-Approximated RL Project

Implements:
- `ReplayBuffer`: Uniform circular experience replay buffer for DQN, DDQN, TD3, and SAC.
- `SumTree`: Binary segment tree supporting O(log N) priority updates and stratified sampling.
- `PrioritizedReplayBuffer`: Schaul et al. (2016) Proportional PER with p_i = (|delta_i| + eps)^alpha
  and importance-sampling weights w_i = (N * P(i))^{-beta} / max_j w_j.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch


class ReplayBuffer:
    """Uniform circular experience replay buffer."""

    def __init__(
        self,
        capacity: int,
        obs_shape: Tuple[int, ...],
        action_dim: int = 1,
        discrete_action: bool = False,
        device: str = "cpu",
        seed: int = 42,
    ):
        self.capacity = int(capacity)
        self.device = torch.device(device)
        self.discrete_action = discrete_action
        self.rng = np.random.default_rng(seed)

        self.obs_buf = np.zeros((self.capacity, *obs_shape), dtype=np.float32)
        self.next_obs_buf = np.zeros((self.capacity, *obs_shape), dtype=np.float32)
        if discrete_action:
            self.act_buf = np.zeros((self.capacity,), dtype=np.int64)
        else:
            self.act_buf = np.zeros((self.capacity, action_dim), dtype=np.float32)
        self.rew_buf = np.zeros((self.capacity,), dtype=np.float32)
        self.done_buf = np.zeros((self.capacity,), dtype=np.float32)

        self.ptr = 0
        self.size = 0

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray | int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        self.obs_buf[self.ptr] = obs
        self.act_buf[self.ptr] = action
        self.rew_buf[self.ptr] = reward
        self.next_obs_buf[self.ptr] = next_obs
        self.done_buf[self.ptr] = float(done)

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        idxs = self.rng.integers(0, self.size, size=batch_size)
        obs = torch.as_tensor(self.obs_buf[idxs], dtype=torch.float32, device=self.device)
        if self.discrete_action:
            acts = torch.as_tensor(self.act_buf[idxs], dtype=torch.long, device=self.device)
        else:
            acts = torch.as_tensor(self.act_buf[idxs], dtype=torch.float32, device=self.device)
        rews = torch.as_tensor(self.rew_buf[idxs], dtype=torch.float32, device=self.device)
        next_obs = torch.as_tensor(self.next_obs_buf[idxs], dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(self.done_buf[idxs], dtype=torch.float32, device=self.device)
        weights = torch.ones_like(rews)
        return obs, acts, rews, next_obs, dones, weights, idxs


class SumTree:
    """Binary SumTree for O(log N) proportional priority sampling."""

    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self.tree = np.zeros(2 * self.capacity - 1, dtype=np.float64)

    def update(self, data_idx: int, priority: float) -> None:
        tree_idx = data_idx + self.capacity - 1
        change = priority - self.tree[tree_idx]
        self.tree[tree_idx] = priority
        while tree_idx != 0:
            tree_idx = (tree_idx - 1) // 2
            self.tree[tree_idx] += change

    def get_leaf(self, value: float) -> Tuple[int, float]:
        parent_idx = 0
        while True:
            left_idx = 2 * parent_idx + 1
            right_idx = left_idx + 1
            if left_idx >= len(self.tree):
                leaf_idx = parent_idx
                break
            if value <= self.tree[left_idx] or self.tree[right_idx] == 0.0:
                parent_idx = left_idx
            else:
                value -= self.tree[left_idx]
                parent_idx = right_idx
        data_idx = leaf_idx - self.capacity + 1
        return data_idx, float(self.tree[leaf_idx])

    @property
    def total_priority(self) -> float:
        return float(self.tree[0])


class PrioritizedReplayBuffer(ReplayBuffer):
    """
    Schaul et al. (2016) Proportional Prioritised Experience Replay (PER) (Member 2).
    """

    def __init__(
        self,
        capacity: int,
        obs_shape: Tuple[int, ...],
        action_dim: int = 1,
        discrete_action: bool = True,
        alpha: float = 0.5,
        beta_start: float = 0.4,
        beta_frames: int = 6000,
        eps: float = 1e-5,
        device: str = "cpu",
        seed: int = 42,
    ):
        super().__init__(capacity, obs_shape, action_dim, discrete_action, device, seed=seed)
        self.alpha = float(alpha)
        self.beta_start = float(beta_start)
        self.beta_frames = int(beta_frames)
        self.eps = float(eps)
        self.frame = 1
        self.max_priority = 1.0
        self.tree = SumTree(self.capacity)

    def _beta(self) -> float:
        frac = min(1.0, self.frame / max(1, self.beta_frames))
        return self.beta_start + frac * (1.0 - self.beta_start)

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray | int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        idx = self.ptr
        super().add(obs, action, reward, next_obs, done)
        self.tree.update(idx, self.max_priority ** self.alpha)

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        self.frame += 1
        beta = self._beta()
        idxs = np.empty(batch_size, dtype=np.int64)
        priorities = np.empty(batch_size, dtype=np.float64)

        total_p = max(self.tree.total_priority, 1e-8)
        segment = total_p / batch_size

        for i in range(batch_size):
            low = segment * i
            high = segment * (i + 1)
            s = self.rng.uniform(low, high)
            data_idx, p = self.tree.get_leaf(s)
            if data_idx >= self.size:
                data_idx = int(self.rng.integers(0, self.size))
                p = max(self.tree.tree[data_idx + self.capacity - 1], 1e-6)
            idxs[i] = data_idx
            priorities[i] = max(p, 1e-8)

        probs = priorities / total_p
        weights = (self.size * probs) ** (-beta)
        weights = weights / (np.max(weights) + 1e-8)

        obs = torch.as_tensor(self.obs_buf[idxs], dtype=torch.float32, device=self.device)
        if self.discrete_action:
            acts = torch.as_tensor(self.act_buf[idxs], dtype=torch.long, device=self.device)
        else:
            acts = torch.as_tensor(self.act_buf[idxs], dtype=torch.float32, device=self.device)
        rews = torch.as_tensor(self.rew_buf[idxs], dtype=torch.float32, device=self.device)
        next_obs = torch.as_tensor(self.next_obs_buf[idxs], dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(self.done_buf[idxs], dtype=torch.float32, device=self.device)
        weights_t = torch.as_tensor(weights, dtype=torch.float32, device=self.device)
        return obs, acts, rews, next_obs, dones, weights_t, idxs

    def update_priorities(self, idxs: np.ndarray, td_errors: np.ndarray) -> None:
        priorities = np.clip(np.abs(td_errors) + self.eps, 1e-5, 5.0)
        for idx, p in zip(idxs, priorities):
            p_val = float(p)
            self.max_priority = max(self.max_priority, p_val)
            self.tree.update(int(idx), p_val ** self.alpha)
