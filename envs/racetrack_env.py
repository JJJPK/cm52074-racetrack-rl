"""
Unified Autonomous Racetrack Gymnasium Environment & Wrappers (Member 1)
CM52074: Reinforcement Learning 1 — Function-Approximated RL Project

Implements Option C (Two-Stage Hybrid Progression) from the Project Blueprint:
- Stage 1 (`obs_mode="features"`): Continuous 16D kinematic & 6-ray LiDAR telemetry
  state space (|S| = infinity), with frame-stacking support (k=1 or k=4).
- Stage 2 (`obs_mode="pixels"`): 84 x 84 x k top-down grayscale image observations
  (compatible with both our fast procedural spline circuit renderer and Gymnasium's
  Box2D `CarRacing-v3` when `backend="box2d"` is selected).
- Action Modes:
  - `discrete_5`: 5 discrete actions (Coast, Left, Right, Gas, Brake)
  - `discrete_9`: 9 fine-grained discrete actions (adds combined cornering actions)
  - `continuous`: 3D continuous control [steering in [-1,1], throttle in [0,1], brake in [0,1]]
- Reward Modes:
  - `standard`: -0.1/step + 1000/N per new track tile visited - 100 off-track termination
  - `shaped`: standard reward + longitudinal centerline velocity alignment bonus
              - off-track shoulder penalty - steering jerk penalty ||a_t - a_{t-1}||_2^2
"""

from __future__ import annotations

from collections import deque
from typing import Any, Dict, Optional, Tuple

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    gym = None
    spaces = None


# Discrete Action Lookup Tables (Member 1 Ablation: 5 vs. 9 Discrete Actions)
DISCRETE_5_ACTIONS = np.array(
    [
        [0.0, 0.0, 0.0],    # 0: Coast / Do nothing
        [-0.8, 0.25, 0.0],  # 1: Steer Left (gentle gas)
        [0.8, 0.25, 0.0],   # 2: Steer Right (gentle gas)
        [0.0, 0.85, 0.0],   # 3: Accelerate Straight
        [0.0, 0.0, 0.75],   # 4: Brake
    ],
    dtype=np.float32,
)

DISCRETE_9_ACTIONS = np.array(
    [
        [0.0, 0.0, 0.0],    # 0: Coast
        [0.0, 0.9, 0.0],    # 1: Full Throttle Straight
        [0.0, 0.45, 0.0],   # 2: Cruise Throttle Straight
        [0.0, 0.0, 0.8],    # 3: Hard Brake
        [-0.45, 0.55, 0.0], # 4: Gentle Left + Gas
        [0.45, 0.55, 0.0],  # 5: Gentle Right + Gas
        [-0.9, 0.3, 0.0],   # 6: Sharp Left + Low Gas
        [0.9, 0.3, 0.0],    # 7: Sharp Right + Low Gas
        [0.0, 0.0, 0.35],   # 8: Trail Brake
    ],
    dtype=np.float32,
)


_CIRCUIT_CACHE: Dict[Tuple[int, float, int], "ProceduralCircuit"] = {}


def get_cached_circuit(num_tiles: int, track_width: float, seed: int) -> "ProceduralCircuit":
    key = (int(num_tiles), float(track_width), int(seed))
    if key not in _CIRCUIT_CACHE:
        _CIRCUIT_CACHE[key] = ProceduralCircuit(num_tiles, track_width, seed)
    return _CIRCUIT_CACHE[key]


class ProceduralCircuit:
    """
    Generates closed 2D procedural racetracks parameterised by a random seed.
    Produces N_tiles waypoints with centerline coordinates, tangent angles,
    normal vectors, and local curvature values.
    """

    def __init__(self, num_tiles: int = 200, track_width: float = 10.0, seed: int = 0):
        self.num_tiles = num_tiles
        self.track_width = track_width
        self.seed = seed
        self._build_circuit(seed)

    def _build_circuit(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        angles = np.linspace(0.0, 2.0 * np.pi, self.num_tiles, endpoint=False)

        # Harmonic radial perturbation creates realistic hairpins, chicanes, and straights
        base_radius = 65.0
        a2 = rng.uniform(6.0, 14.0)
        a3 = rng.uniform(5.0, 12.0)
        a4 = rng.uniform(3.0, 8.0)
        p2 = rng.uniform(0, 2 * np.pi)
        p3 = rng.uniform(0, 2 * np.pi)
        p4 = rng.uniform(0, 2 * np.pi)

        radii = (
            base_radius
            + a2 * np.cos(2 * angles + p2)
            + a3 * np.sin(3 * angles + p3)
            + a4 * np.cos(4 * angles + p4)
        )

        x = radii * np.cos(angles)
        y = radii * np.sin(angles)
        self.centerline = np.stack([x, y], axis=1).astype(np.float32)

        # Compute tangents, normals, segment lengths, and signed curvature
        next_pts = np.roll(self.centerline, -1, axis=0)
        prev_pts = np.roll(self.centerline, 1, axis=0)
        tangents = next_pts - prev_pts
        norms = np.linalg.norm(tangents, axis=1, keepdims=True) + 1e-8
        self.tangents = (tangents / norms).astype(np.float32)
        self.heading_angles = np.arctan2(self.tangents[:, 1], self.tangents[:, 0]).astype(np.float32)

        # Left-pointing unit normal: (-ty, tx)
        self.normals = np.stack([-self.tangents[:, 1], self.tangents[:, 0]], axis=1).astype(np.float32)

        # Signed curvature d(psi)/ds
        dpsi = np.roll(self.heading_angles, -1) - self.heading_angles
        dpsi = (dpsi + np.pi) % (2.0 * np.pi) - np.pi
        seg_len = np.linalg.norm(next_pts - self.centerline, axis=1) + 1e-6
        self.curvatures = (dpsi / seg_len).astype(np.float32)
        self.segment_lengths = seg_len.astype(np.float32)
        self.total_length = float(np.sum(seg_len))

        # Inner and outer track boundaries for rendering and LiDAR
        half_w = 0.5 * self.track_width
        self.left_border = self.centerline + half_w * self.normals
        self.right_border = self.centerline - half_w * self.normals

    def project(self, pos: np.ndarray) -> Tuple[int, float, float, float]:
        """
        Projects a 2D world position onto the closest track tile.
        Returns:
            tile_idx: index of closest centerline tile in [0, num_tiles-1]
            lat_offset: signed lateral distance from centerline (+left, -right)
            track_heading: tangent heading angle at closest tile
            long_coord: local longitudinal projection along segment
        """
        diffs = pos[None, :] - self.centerline  # (N, 2)
        dists_sq = np.sum(diffs * diffs, axis=1)
        idx = int(np.argmin(dists_sq))
        rel = pos - self.centerline[idx]
        lat_offset = float(np.dot(rel, self.normals[idx]))
        long_coord = float(np.dot(rel, self.tangents[idx]))
        track_heading = float(self.heading_angles[idx])
        return idx, lat_offset, track_heading, long_coord


class RacetrackEnv:
    """
    Unified Autonomous Racetrack Environment supporting:
    - Continuous 16D kinematic/raycast telemetry features (`obs_mode="features"`)
    - 84x84 top-down pixel rendering (`obs_mode="pixels"`)
    - Temporal frame stacking (`frame_stack=1` or `4`)
    - Discrete (5 or 9 actions) and Continuous (3D) action spaces
    - Standard tile-progress reward vs. Shaped reward
    """

    def __init__(
        self,
        obs_mode: str = "features",
        action_mode: str = "continuous",
        reward_mode: str = "standard",
        frame_stack: int = 1,
        max_steps: int = 600,
        num_tiles: int = 200,
        track_width: float = 10.0,
        seed: int = 42,
    ):
        assert obs_mode in ("features", "pixels"), f"Unsupported obs_mode: {obs_mode}"
        assert action_mode in ("discrete_5", "discrete_9", "continuous"), f"Unsupported action_mode: {action_mode}"
        assert reward_mode in ("standard", "shaped"), f"Unsupported reward_mode: {reward_mode}"

        self.obs_mode = obs_mode
        self.action_mode = action_mode
        self.reward_mode = reward_mode
        self.frame_stack = int(frame_stack)
        self.max_steps = int(max_steps)
        self.num_tiles = int(num_tiles)
        self.track_width = float(track_width)
        self.base_seed = int(seed)

        # Vehicle physical constants (dynamic bicycle model with tyre slip/drag)
        self.dt = 0.1
        self.wheelbase = 2.6
        self.max_steer = 0.52       # ~30 deg max steering angle
        self.max_speed = 26.0       # m/s
        self.min_speed = 0.0
        self.engine_accel = 13.5    # m/s^2
        self.brake_decel = 18.0     # m/s^2
        self.drag_coeff = 0.045
        self.rolling_resist = 0.35
        self.corner_stiffness = 0.22

        # 6 forward LiDAR ray angles relative to vehicle heading
        self.ray_angles = np.deg2rad([-60.0, -30.0, -10.0, 10.0, 30.0, 60.0]).astype(np.float32)
        self.max_ray_range = 25.0

        # Base single-frame feature dimension = 16
        self.single_feature_dim = 16
        if self.obs_mode == "features":
            self.obs_shape = (self.single_feature_dim * self.frame_stack,)
        else:
            self.obs_shape = (self.frame_stack, 84, 84)

        if self.action_mode == "discrete_5":
            self.n_actions = 5
            self.action_dim = 5
        elif self.action_mode == "discrete_9":
            self.n_actions = 9
            self.action_dim = 9
        else:
            self.n_actions = None
            self.action_dim = 3

        if spaces is not None:
            if self.obs_mode == "features":
                self.observation_space = spaces.Box(
                    low=-np.inf, high=np.inf, shape=self.obs_shape, dtype=np.float32
                )
            else:
                self.observation_space = spaces.Box(
                    low=0.0, high=1.0, shape=self.obs_shape, dtype=np.float32
                )

            if self.action_mode in ("discrete_5", "discrete_9"):
                self.action_space = spaces.Discrete(self.n_actions)
            else:
                self.action_space = spaces.Box(
                    low=np.array([-1.0, 0.0, 0.0], dtype=np.float32),
                    high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
                    dtype=np.float32,
                )

        self.circuit = get_cached_circuit(self.num_tiles, self.track_width, self.base_seed)
        self.frames: deque = deque(maxlen=self.frame_stack)
        self.trajectory: list = []
        self.reset(seed=self.base_seed)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self.circuit = get_cached_circuit(self.num_tiles, self.track_width, int(seed))

        # Place ego vehicle at tile 0 aligned with track tangent
        self.pos = self.circuit.centerline[0].copy().astype(np.float32)
        self.heading = float(self.circuit.heading_angles[0])
        self.speed = 2.0
        self.lat_vel = 0.0
        self.yaw_rate = 0.0
        self.steer_angle = 0.0

        self.prev_action = np.zeros(3, dtype=np.float32)
        self.current_tile = 0
        self.visited_tiles = {0}
        self.steps = 0
        self.off_track_steps = 0
        self.total_jerk = 0.0
        self.trajectory = [self.pos.copy()]

        first_frame = self._get_single_obs()
        self.frames.clear()
        for _ in range(self.frame_stack):
            self.frames.append(first_frame.copy())

        info = {
            "tile_idx": 0,
            "tiles_visited": 1,
            "completion_pct": 100.0 / self.num_tiles,
            "speed": self.speed,
            "lat_offset": 0.0,
            "lap_completed": False,
        }
        return self._stack_obs(), info

    def _decode_action(self, action: Any) -> np.ndarray:
        if self.action_mode == "discrete_5":
            idx = int(np.asarray(action).item())
            return DISCRETE_5_ACTIONS[idx].copy()
        elif self.action_mode == "discrete_9":
            idx = int(np.asarray(action).item())
            return DISCRETE_9_ACTIONS[idx].copy()
        else:
            act = np.asarray(action, dtype=np.float32).flatten()
            steer = float(np.clip(act[0], -1.0, 1.0))
            gas = float(np.clip(act[1], 0.0, 1.0))
            brake = float(np.clip(act[2], 0.0, 1.0))
            return np.array([steer, gas, brake], dtype=np.float32)

    def step(self, action: Any) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self.steps += 1
        u = self._decode_action(action)
        steer_cmd, gas_cmd, brake_cmd = float(u[0]), float(u[1]), float(u[2])

        # Compute action jerk ||a_t - a_{t-1}||_2
        action_diff = u - self.prev_action
        step_jerk = float(np.linalg.norm(action_diff))
        self.total_jerk += step_jerk

        # First-order steering actuator lag
        target_steer = steer_cmd * self.max_steer
        self.steer_angle += 0.45 * (target_steer - self.steer_angle)

        # Check if currently on grass shoulder (|lat_offset| > 0.5 * track_width)
        _, pre_lat, _, _ = self.circuit.project(self.pos)
        half_w = 0.5 * self.track_width
        on_grass = abs(pre_lat) > half_w

        # Longitudinal dynamics with grass friction penalty and centrifugal slip
        grass_drag = 3.5 if on_grass else 0.0
        accel = (
            self.engine_accel * gas_cmd
            - self.brake_decel * brake_cmd
            - self.drag_coeff * (self.speed ** 2)
            - (self.rolling_resist + grass_drag) * np.sign(self.speed)
        )
        self.speed = float(np.clip(self.speed + accel * self.dt, self.min_speed, self.max_speed))

        # Kinematic bicycle yaw dynamics + high-speed understeer/slip factor
        slip_factor = 1.0 / (1.0 + 0.008 * (self.speed ** 2))
        if on_grass:
            slip_factor *= 0.65
        self.yaw_rate = (self.speed / self.wheelbase) * np.tan(self.steer_angle) * slip_factor
        self.heading = float((self.heading + self.yaw_rate * self.dt + np.pi) % (2.0 * np.pi) - np.pi)

        # Lateral drift velocity from centrifugal acceleration at high cornering speeds
        centrifugal = (self.speed * self.yaw_rate) * self.corner_stiffness
        self.lat_vel = 0.65 * self.lat_vel - 0.35 * centrifugal

        # Update 2D world position
        forward_vec = np.array([np.cos(self.heading), np.sin(self.heading)], dtype=np.float32)
        left_vec = np.array([-np.sin(self.heading), np.cos(self.heading)], dtype=np.float32)
        self.pos = self.pos + (self.speed * forward_vec + self.lat_vel * left_vec) * self.dt
        self.trajectory.append(self.pos.copy())

        # Project new position onto track
        tile_idx, lat_offset, track_heading, _ = self.circuit.project(self.pos)
        heading_err = float((self.heading - track_heading + np.pi) % (2.0 * np.pi) - np.pi)

        # Count newly visited forward track tiles (preventing reverse-direction exploit)
        delta_tile = (tile_idx - self.current_tile) % self.num_tiles
        new_tiles = 0
        if 0 < delta_tile <= 12:
            for step_i in range(1, delta_tile + 1):
                t_i = (self.current_tile + step_i) % self.num_tiles
                if t_i not in self.visited_tiles:
                    self.visited_tiles.add(t_i)
                    new_tiles += 1
            self.current_tile = tile_idx

        # Standard CarRacing-v3 style reward
        reward = -0.1 + (1000.0 / self.num_tiles) * new_tiles

        # Optional Reward Shaping (RQ3 & Member 6 Ablation)
        if self.reward_mode == "shaped":
            long_progress_vel = self.speed * np.cos(heading_err)
            center_bonus = max(0.0, 1.0 - (abs(lat_offset) / half_w) ** 2)
            vel_bonus = 0.045 * (long_progress_vel / self.max_speed) * center_bonus
            grass_penalty = -0.45 if abs(lat_offset) > half_w else 0.0
            jerk_penalty = -0.06 * float(np.sum(action_diff ** 2))
            stall_penalty = -0.15 if self.speed < 1.0 else 0.0
            reward += float(vel_bonus + grass_penalty + jerk_penalty + stall_penalty)

        self.prev_action = u.copy()

        # Check termination conditions
        terminated = False
        truncated = False
        lap_completed = len(self.visited_tiles) >= self.num_tiles

        if lap_completed:
            reward += 50.0  # Lap completion bonus
            terminated = True
        elif abs(lat_offset) > 1.45 * half_w:
            # Completely left the track boundary
            reward -= 100.0
            terminated = True

        if self.steps >= self.max_steps and not terminated:
            truncated = True

        obs_single = self._get_single_obs(tile_idx, lat_offset, heading_err)
        self.frames.append(obs_single)

        info = {
            "tile_idx": tile_idx,
            "tiles_visited": len(self.visited_tiles),
            "completion_pct": 100.0 * len(self.visited_tiles) / self.num_tiles,
            "speed": self.speed,
            "lat_offset": lat_offset,
            "heading_err": heading_err,
            "step_jerk": step_jerk,
            "mean_jerk": self.total_jerk / max(1, self.steps),
            "lap_completed": lap_completed,
            "steps": self.steps,
        }
        return self._stack_obs(), float(reward), terminated, truncated, info

    def _compute_lidar(self, lat_offset: float, heading_err: float, tile_idx: int) -> np.ndarray:
        """
        Computes 6 normalized ray distances in [0, 1] from ego vehicle to track edges
        using vectorized local curved-corridor geometry.
        """
        half_w = 0.5 * self.track_width
        local_curv = float(self.circuit.curvatures[(tile_idx + 4) % self.num_tiles])
        total_ang = heading_err + self.ray_angles
        sin_a = np.sin(total_ang)
        cos_a = np.cos(total_ang)
        effective_sin = sin_a - 3.5 * local_curv * np.maximum(0.0, cos_a)

        d = np.where(
            np.abs(effective_sin) < 1e-3,
            self.max_ray_range,
            np.where(
                effective_sin > 0.0,
                np.maximum(0.0, (half_w - lat_offset) / np.where(effective_sin > 0.0, effective_sin, 1.0)),
                np.maximum(0.0, (-half_w - lat_offset) / np.where(effective_sin < 0.0, effective_sin, -1.0)),
            ),
        )
        return np.clip(d / self.max_ray_range, 0.0, 1.0).astype(np.float32)

    def _get_single_obs(
        self,
        tile_idx: Optional[int] = None,
        lat_offset: Optional[float] = None,
        heading_err: Optional[float] = None,
    ) -> np.ndarray:
        if tile_idx is None or lat_offset is None or heading_err is None:
            tile_idx, lat_offset, track_heading, _ = self.circuit.project(self.pos)
            heading_err = float((self.heading - track_heading + np.pi) % (2.0 * np.pi) - np.pi)

        if self.obs_mode == "features":
            half_w = 0.5 * self.track_width
            # Lookahead track curvatures at +3, +8, +15, +25 tiles ahead
            c1 = float(self.circuit.curvatures[(tile_idx + 3) % self.num_tiles]) * 15.0
            c2 = float(self.circuit.curvatures[(tile_idx + 8) % self.num_tiles]) * 15.0
            c3 = float(self.circuit.curvatures[(tile_idx + 15) % self.num_tiles]) * 15.0
            c4 = float(self.circuit.curvatures[(tile_idx + 25) % self.num_tiles]) * 15.0

            lidar = self._compute_lidar(lat_offset, heading_err, tile_idx)

            feat = np.array(
                [
                    np.clip(lat_offset / half_w, -2.0, 2.0),
                    np.sin(heading_err),
                    np.cos(heading_err),
                    self.speed / self.max_speed,
                    np.clip(self.lat_vel / 5.0, -1.0, 1.0),
                    np.clip(self.yaw_rate / 2.5, -1.0, 1.0),
                    self.steer_angle / self.max_steer,
                    np.clip(c1, -1.5, 1.5),
                    np.clip(c2, -1.5, 1.5),
                    np.clip(c3, -1.5, 1.5),
                    *lidar,
                ],
                dtype=np.float32,
            )
            return feat
        else:
            return self._render_ego_Crop_84x84()

    def _render_ego_Crop_84x84(self) -> np.ndarray:
        """
        Renders an 84x84 ego-centric top-down grayscale image of the racetrack
        around the vehicle (Stage 2 CNN pixel observation).
        """
        img = np.full((84, 84), 0.25, dtype=np.float32)  # Grass background
        view_radius = 28.0
        scale = 84.0 / (2.0 * view_radius)

        cos_h = np.cos(-self.heading + np.pi / 2.0)
        sin_h = np.sin(-self.heading + np.pi / 2.0)
        rot = np.array([[cos_h, -sin_h], [sin_h, cos_h]], dtype=np.float32)

        rel_pts = (self.circuit.centerline - self.pos[None, :]) @ rot.T
        px = (42.0 + rel_pts[:, 0] * scale).astype(np.int32)
        py = (64.0 - rel_pts[:, 1] * scale).astype(np.int32)

        road_rad = max(2, int(0.5 * self.track_width * scale))
        for x_i, y_i in zip(px, py):
            if -road_rad <= x_i < 84 + road_rad and -road_rad <= y_i < 84 + road_rad:
                x0, x1 = max(0, x_i - road_rad), min(84, x_i + road_rad + 1)
                y0, y1 = max(0, y_i - road_rad), min(84, y_i + road_rad + 1)
                img[y0:y1, x0:x1] = 0.65

        # Draw ego car at (42, 64)
        img[61:67, 40:44] = 1.0
        return img

    def _stack_obs(self) -> np.ndarray:
        if self.obs_mode == "features":
            return np.concatenate(list(self.frames), axis=0).astype(np.float32)
        else:
            return np.stack(list(self.frames), axis=0).astype(np.float32)


class CarRacingV3Wrapper:
    """
    Gymnasium CarRacing-v3 (Box2D) Wrapper supporting Stage 2 (84x84x4 grayscale
    frame-stacked CNN observations), Discrete-5 / Discrete-9 / Continuous actions,
    action repeat (frame skip), and optional off-track grass/jerk reward shaping.
    """

    def __init__(
        self,
        action_mode: str = "continuous",
        reward_mode: str = "standard",
        frame_stack: int = 4,
        action_repeat: int = 4,
        seed: int = 42,
    ):
        assert gym is not None, "gymnasium[box2d] is required for CarRacingV3Wrapper"
        self.env = gym.make("CarRacing-v3", continuous=True, render_mode="rgb_array")
        self.action_mode = action_mode
        self.reward_mode = reward_mode
        self.frame_stack = frame_stack
        self.action_repeat = action_repeat
        self.base_seed = seed
        self.obs_shape = (frame_stack, 84, 84)
        self.frames: deque = deque(maxlen=frame_stack)
        self.prev_action = np.zeros(3, dtype=np.float32)

        if action_mode == "discrete_5":
            self.n_actions = 5
            self.action_dim = 5
        elif action_mode == "discrete_9":
            self.n_actions = 9
            self.action_dim = 9
        else:
            self.n_actions = None
            self.action_dim = 3

    @staticmethod
    def _preprocess_rgb_96_to_84(rgb: np.ndarray) -> np.ndarray:
        # Crop bottom dashboard bar (first 84 rows, center 84 cols) & convert to grayscale [0, 1]
        cropped = rgb[:84, 6:90, :]
        gray = (
            0.299 * cropped[:, :, 0]
            + 0.587 * cropped[:, :, 1]
            + 0.114 * cropped[:, :, 2]
        ) / 255.0
        return gray.astype(np.float32)

    def reset(self, *, seed: Optional[int] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        rgb, info = self.env.reset(seed=seed if seed is not None else self.base_seed)
        frame = self._preprocess_rgb_96_to_84(rgb)
        self.frames.clear()
        for _ in range(self.frame_stack):
            self.frames.append(frame.copy())
        self.prev_action = np.zeros(3, dtype=np.float32)
        return np.stack(list(self.frames), axis=0), info

    def step(self, action: Any) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        if self.action_mode == "discrete_5":
            u = DISCRETE_5_ACTIONS[int(np.asarray(action).item())].copy()
        elif self.action_mode == "discrete_9":
            u = DISCRETE_9_ACTIONS[int(np.asarray(action).item())].copy()
        else:
            u = np.asarray(action, dtype=np.float32).flatten()
            u = np.array(
                [np.clip(u[0], -1.0, 1.0), np.clip(u[1], 0.0, 1.0), np.clip(u[2], 0.0, 1.0)],
                dtype=np.float32,
            )

        total_reward = 0.0
        terminated = False
        truncated = False
        info: Dict[str, Any] = {}
        rgb = None
        for _ in range(self.action_repeat):
            rgb, r, terminated, truncated, info = self.env.step(u)
            if self.reward_mode == "shaped" and rgb is not None:
                # Detect green grass pixels around car center (rows 65:77, cols 44:52)
                car_patch = rgb[65:77, 44:52, :]
                green_dominance = np.mean(car_patch[:, :, 1].astype(np.float32) - car_patch[:, :, 0].astype(np.float32))
                if green_dominance > 25.0:
                    r -= 0.4
                r -= 0.05 * float(np.sum((u - self.prev_action) ** 2))
            total_reward += float(r)
            if terminated or truncated:
                break

        self.prev_action = u.copy()
        if rgb is not None:
            self.frames.append(self._preprocess_rgb_96_to_84(rgb))
        return np.stack(list(self.frames), axis=0), total_reward, terminated, truncated, info

    def close(self) -> None:
        self.env.close()
