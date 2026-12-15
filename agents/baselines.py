"""
Baseline Controllers: Random Agent & Classical PD/PID Lookahead Controller
CM52074: Reinforcement Learning 1 — Function-Approximated RL Project
"""

from __future__ import annotations

import numpy as np


class RandomAgent:
    """Uniform random action baseline (mandatory lower-bound sanity check)."""

    def __init__(self, action_mode: str = "continuous", n_actions: int = 5, seed: int = 42):
        self.action_mode = action_mode
        self.n_actions = n_actions
        self.rng = np.random.default_rng(seed)

    def select_action(self, obs: np.ndarray, deterministic: bool = False):
        if self.action_mode in ("discrete_5", "discrete_9"):
            return int(self.rng.integers(0, self.n_actions))
        steer = float(self.rng.uniform(-1.0, 1.0))
        gas = float(self.rng.uniform(0.0, 1.0))
        brake = float(self.rng.uniform(0.0, 0.5))
        return np.array([steer, gas, brake], dtype=np.float32)


class PIDControllerAgent:
    """
    Classical Proportional-Derivative (PD) Lane-Centring & Curvature-Adaptive Speed
    Controller used as a non-trivial classical control benchmark.
    """

    def __init__(self, kp_lat: float = 0.85, kd_head: float = 1.35, kf_curv: float = 0.55):
        self.kp_lat = kp_lat
        self.kd_head = kd_head
        self.kf_curv = kf_curv

    def select_action(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        # Use latest 16D telemetry slice if frame-stacked
        feat = obs[-16:]
        lat_norm = float(feat[0])       # lateral offset / half_width (+left, -right)
        sin_h = float(feat[1])          # sin(heading_err)
        speed_norm = float(feat[3])     # speed / max_speed
        yaw_norm = float(feat[5])
        c1 = float(feat[7])             # upcoming curvature lookahead
        c2 = float(feat[8])

        # PD steering control + curvature feedforward
        steer = -self.kp_lat * lat_norm - self.kd_head * sin_h - 0.25 * yaw_norm + self.kf_curv * c1
        steer = float(np.clip(steer, -1.0, 1.0))

        # Target speed decreases in sharp corners (high |c1| or |c2|)
        corner_severity = max(abs(c1), abs(c2))
        target_speed_norm = float(np.clip(0.68 - 0.30 * corner_severity, 0.28, 0.68))

        speed_err = target_speed_norm - speed_norm
        if speed_err >= 0.0:
            gas = float(np.clip(1.6 * speed_err + 0.18, 0.0, 0.85))
            brake = 0.0
        else:
            gas = 0.0
            brake = float(np.clip(-1.5 * speed_err, 0.0, 0.75))

        return np.array([steer, gas, brake], dtype=np.float32)
