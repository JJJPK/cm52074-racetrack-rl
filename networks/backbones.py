"""
Shared Neural Network Backbones & Policy/Value Heads (Member 2 & Member 4)
CM52074: Reinforcement Learning 1 — Function-Approximated RL Project

Includes:
- `MLPFeatureEncoder`: 2-layer orthogonal-initialised MLP for continuous kinematic/LiDAR features
- `NatureCNNEncoder`: 3-layer convolutional encoder for 84x84xk grayscale frame stacks
- `QNetwork` & `DuelingQNetwork`: Standard vs. Dueling V(s) + A(s,a) value-stream heads
- `GaussianActorCritic`: On-policy Actor-Critic with state-independent log_std (A2C / PPO-Gaussian)
- `BetaActorCritic`: On-policy Actor-Critic with bounded Beta(alpha, beta) policy (Member 4 PPO-Beta)
- `DeterministicActor` & `TwinQCritic`: Off-policy actor & twin critics (Member 5 TD3)
- `SquashedGaussianActor`: Off-policy tanh-squashed Gaussian policy with log-det-Jacobian (Member 6 SAC)
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Beta, Normal


def orthogonal_init(module: nn.Module, gain: float = np.sqrt(2)) -> nn.Module:
    if isinstance(module, (nn.Linear, nn.Conv2d)):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.constant_(module.bias, 0.0)
    return module


class MLPFeatureEncoder(nn.Module):
    """Encodes 1D continuous telemetry/raycast vectors into a latent representation."""

    def __init__(self, input_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.output_dim = hidden_dim
        self.net = nn.Sequential(
            orthogonal_init(nn.Linear(input_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            orthogonal_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class NatureCNNEncoder(nn.Module):
    """
    Mnih et al. (2015) Nature-DQN convolutional encoder for (C, 84, 84) pixel stacks.
    """

    def __init__(self, in_channels: int = 4, hidden_dim: int = 256):
        super().__init__()
        self.output_dim = hidden_dim
        self.conv = nn.Sequential(
            orthogonal_init(nn.Conv2d(in_channels, 32, kernel_size=8, stride=4)),
            nn.ReLU(),
            orthogonal_init(nn.Conv2d(32, 64, kernel_size=4, stride=2)),
            nn.ReLU(),
            orthogonal_init(nn.Conv2d(64, 64, kernel_size=3, stride=1)),
            nn.ReLU(),
            nn.Flatten(),
        )
        # 84 -> 20 -> 9 -> 7: 64 * 7 * 7 = 3136
        self.fc = nn.Sequential(
            orthogonal_init(nn.Linear(3136, hidden_dim)),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.conv(x))


def build_encoder(obs_shape: Tuple[int, ...], hidden_dim: int = 128) -> nn.Module:
    if len(obs_shape) == 1:
        return MLPFeatureEncoder(obs_shape[0], hidden_dim=hidden_dim)
    elif len(obs_shape) == 3:
        return NatureCNNEncoder(in_channels=obs_shape[0], hidden_dim=hidden_dim)
    raise ValueError(f"Unsupported observation shape: {obs_shape}")


class QNetwork(nn.Module):
    """Standard single-stream Q-network for Vanilla DQN and Double DQN (Member 1)."""

    def __init__(self, obs_shape: Tuple[int, ...], n_actions: int, hidden_dim: int = 128):
        super().__init__()
        self.encoder = build_encoder(obs_shape, hidden_dim)
        self.head = nn.Sequential(
            orthogonal_init(nn.Linear(self.encoder.output_dim, hidden_dim)),
            nn.ReLU(),
            orthogonal_init(nn.Linear(hidden_dim, n_actions), gain=1.0),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        z = self.encoder(obs)
        return self.head(z)


class DuelingQNetwork(nn.Module):
    """
    Wang et al. (2016) Dueling Q-Network (Member 2):
    Q(s, a) = V(s) + A(s, a) - (1 / |A|) * sum_{a'} A(s, a')
    """

    def __init__(self, obs_shape: Tuple[int, ...], n_actions: int, hidden_dim: int = 128):
        super().__init__()
        self.encoder = build_encoder(obs_shape, hidden_dim)
        self.value_stream = nn.Sequential(
            orthogonal_init(nn.Linear(self.encoder.output_dim, hidden_dim)),
            nn.ReLU(),
            orthogonal_init(nn.Linear(hidden_dim, 1), gain=1.0),
        )
        self.advantage_stream = nn.Sequential(
            orthogonal_init(nn.Linear(self.encoder.output_dim, hidden_dim)),
            nn.ReLU(),
            orthogonal_init(nn.Linear(hidden_dim, n_actions), gain=1.0),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        z = self.encoder(obs)
        v = self.value_stream(z)
        a = self.advantage_stream(z)
        return v + (a - a.mean(dim=-1, keepdim=True))


class GaussianActorCritic(nn.Module):
    """
    Clipped-Gaussian On-Policy Actor-Critic for A2C and PPO-Clip (Member 3).
    Maps latent state to mean action in [-1,1]x[0,1]^2 and value estimate V(s).
    """

    def __init__(self, obs_shape: Tuple[int, ...], action_dim: int = 3, hidden_dim: int = 128):
        super().__init__()
        self.action_dim = action_dim
        self.actor_encoder = build_encoder(obs_shape, hidden_dim)
        self.critic_encoder = build_encoder(obs_shape, hidden_dim)

        self.actor_mean = orthogonal_init(nn.Linear(self.actor_encoder.output_dim, action_dim), gain=0.01)
        self.actor_log_std = nn.Parameter(torch.full((action_dim,), -0.6))
        self.critic_head = orthogonal_init(nn.Linear(self.critic_encoder.output_dim, 1), gain=1.0)

        self.register_buffer("action_low", torch.tensor([-1.0, 0.0, 0.0], dtype=torch.float32))
        self.register_buffer("action_high", torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32))

    def _compute_mean(self, obs: torch.Tensor) -> torch.Tensor:
        raw = self.actor_mean(self.actor_encoder(obs))
        steer = torch.tanh(raw[..., 0:1])
        pedals = torch.sigmoid(raw[..., 1:3])
        return torch.cat([steer, pedals], dim=-1)

    def get_dist_and_value(self, obs: torch.Tensor) -> Tuple[Normal, torch.Tensor]:
        mean = self._compute_mean(obs)
        std = torch.exp(torch.clamp(self.actor_log_std, -2.5, 0.5)).expand_as(mean)
        dist = Normal(mean, std)
        value = self.critic_head(self.critic_encoder(obs)).squeeze(-1)
        return dist, value

    def act(
        self, obs: torch.Tensor, deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dist, value = self.get_dist_and_value(obs)
        raw_action = dist.mean if deterministic else dist.sample()
        log_prob = dist.log_prob(raw_action).sum(dim=-1)
        clipped_action = torch.max(torch.min(raw_action, self.action_high), self.action_low)
        return clipped_action, raw_action, log_prob, value


class BetaActorCritic(nn.Module):
    """
    Bounded Beta-Distribution On-Policy Actor-Critic for PPO-Beta (Member 4).
    Chou et al. (2017): Parameterises Beta(alpha, beta) with alpha, beta >= 1 over (0, 1)^3
    and maps affine-linearly to [-1, 1] x [0, 1] x [0, 1], eliminating boundary clipping bias.
    """

    def __init__(self, obs_shape: Tuple[int, ...], action_dim: int = 3, hidden_dim: int = 128):
        super().__init__()
        self.action_dim = action_dim
        self.actor_encoder = build_encoder(obs_shape, hidden_dim)
        self.critic_encoder = build_encoder(obs_shape, hidden_dim)

        self.alpha_head = orthogonal_init(nn.Linear(self.actor_encoder.output_dim, action_dim), gain=0.05)
        self.beta_head = orthogonal_init(nn.Linear(self.actor_encoder.output_dim, action_dim), gain=0.05)
        self.critic_head = orthogonal_init(nn.Linear(self.critic_encoder.output_dim, 1), gain=1.0)

        self.register_buffer("action_low", torch.tensor([-1.0, 0.0, 0.0], dtype=torch.float32))
        self.register_buffer("action_high", torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32))

    def get_dist_and_value(self, obs: torch.Tensor) -> Tuple[Beta, torch.Tensor]:
        z = self.actor_encoder(obs)
        # Ensure unimodal concavity alpha, beta >= 1.05 via softplus
        alpha = F.softplus(self.alpha_head(z)) + 1.05
        beta = F.softplus(self.beta_head(z)) + 1.05
        dist = Beta(alpha, beta)
        value = self.critic_head(self.critic_encoder(obs)).squeeze(-1)
        return dist, value

    def _unit_to_env(self, u: torch.Tensor) -> torch.Tensor:
        return self.action_low + u * (self.action_high - self.action_low)

    def act(self, obs: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dist, value = self.get_dist_and_value(obs)
        if deterministic:
            u = dist.mean
        else:
            u = torch.clamp(dist.sample(), 1e-5, 1.0 - 1e-5)
        log_prob = dist.log_prob(u).sum(dim=-1)
        env_action = self._unit_to_env(u)
        return env_action, u, log_prob, value


class DeterministicActor(nn.Module):
    """Deterministic policy mu_theta(s) for Twin Delayed DDPG (TD3, Member 5)."""

    def __init__(self, obs_shape: Tuple[int, ...], action_dim: int = 3, hidden_dim: int = 128):
        super().__init__()
        self.encoder = build_encoder(obs_shape, hidden_dim)
        self.head = nn.Sequential(
            orthogonal_init(nn.Linear(self.encoder.output_dim, hidden_dim)),
            nn.ReLU(),
            orthogonal_init(nn.Linear(hidden_dim, action_dim), gain=0.05),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        raw = self.head(self.encoder(obs))
        steer = torch.tanh(raw[..., 0:1])
        pedals = torch.sigmoid(raw[..., 1:3])
        return torch.cat([steer, pedals], dim=-1)


class TwinQCritic(nn.Module):
    """
    Clipped Double Q-Critics Q_{phi_1}(s, a) and Q_{phi_2}(s, a) shared by TD3 and SAC
    (Members 5 & 6) to suppress positive value overestimation bias in continuous control.
    """

    def __init__(self, obs_shape: Tuple[int, ...], action_dim: int = 3, hidden_dim: int = 128):
        super().__init__()
        self.encoder1 = build_encoder(obs_shape, hidden_dim)
        self.encoder2 = build_encoder(obs_shape, hidden_dim)

        in_dim = self.encoder1.output_dim + action_dim
        self.q1 = nn.Sequential(
            orthogonal_init(nn.Linear(in_dim, hidden_dim)),
            nn.ReLU(),
            orthogonal_init(nn.Linear(hidden_dim, 1), gain=1.0),
        )
        self.q2 = nn.Sequential(
            orthogonal_init(nn.Linear(in_dim, hidden_dim)),
            nn.ReLU(),
            orthogonal_init(nn.Linear(hidden_dim, 1), gain=1.0),
        )

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z1 = torch.cat([self.encoder1(obs), action], dim=-1)
        z2 = torch.cat([self.encoder2(obs), action], dim=-1)
        return self.q1(z1).squeeze(-1), self.q2(z2).squeeze(-1)

    def q1_only(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        z1 = torch.cat([self.encoder1(obs), action], dim=-1)
        return self.q1(z1).squeeze(-1)


class SquashedGaussianActor(nn.Module):
    """
    Reparameterised Tanh-Squashed Gaussian Actor for Soft Actor-Critic (SAC, Member 6).
    Computes exact log-determinant-Jacobian correction for bounded actions in [-1,1]x[0,1]^2.
    """

    LOG_STD_MIN = -5.0
    LOG_STD_MAX = 1.0

    def __init__(self, obs_shape: Tuple[int, ...], action_dim: int = 3, hidden_dim: int = 128):
        super().__init__()
        self.encoder = build_encoder(obs_shape, hidden_dim)
        self.mean_head = orthogonal_init(nn.Linear(self.encoder.output_dim, action_dim), gain=0.05)
        self.log_std_head = orthogonal_init(nn.Linear(self.encoder.output_dim, action_dim), gain=0.05)

        self.register_buffer("action_scale", torch.tensor([1.0, 0.5, 0.5], dtype=torch.float32))
        self.register_buffer("action_bias", torch.tensor([0.0, 0.5, 0.5], dtype=torch.float32))

    def sample(self, obs: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(obs)
        mean = self.mean_head(z)
        log_std = torch.clamp(self.log_std_head(z), self.LOG_STD_MIN, self.LOG_STD_MAX)
        std = torch.exp(log_std)

        if deterministic:
            u = mean
            y = torch.tanh(u)
            action = y * self.action_scale + self.action_bias
            return action, torch.zeros(obs.shape[0], device=obs.device)

        dist = Normal(mean, std)
        u = dist.rsample()  # Reparameterisation trick
        y = torch.tanh(u)
        action = y * self.action_scale + self.action_bias

        # Exact change-of-variables log-probability with Jacobian correction
        log_prob = dist.log_prob(u) - torch.log(self.action_scale * (1.0 - y.pow(2)) + 1e-6)
        log_prob = log_prob.sum(dim=-1)
        return action, log_prob
