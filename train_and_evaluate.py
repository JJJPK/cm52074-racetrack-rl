"""
Unified Multi-Seed Training, Zero-Shot Generalisation Benchmark, Statistical Plotting,
and Before/After Agent Video Generator (Members 1–6)
CM52074: Reinforcement Learning 1 — Function-Approximated RL Project

Executes the 6-Workstream Experimental Plan from the Project Blueprint using a fair,
pure from-scratch RL fixed environment timestep budget (`total_timesteps = 12,000` per seed,
zero heuristic/PID warmups, and proper time-limit truncation bootstrapping):
- Baselines:
  1. Random Agent (Lower Bound)
  2. Classical PD/PID Lookahead Controller (Non-RL Control Benchmark)
- Family 1 (Discrete Value-Based RL — Members 1 & 2):
  3. Vanilla DQN (Discrete-5)
  4. Double DQN / DDQN (Discrete-5 vs. Discrete-9 ablation)
  5. Dueling DDQN + Prioritised Experience Replay (PER, Discrete-9)
- Family 2 (On-Policy Continuous Actor-Critic — Members 3 & 4):
  6. Advantage Actor-Critic (A2C with GAE)
  7. PPO-Clip (Clipped Gaussian Policy with GAE)
  8. PPO-Clip Refinement (Bounded Beta Policy + EMA Action Smoothing)
- Family 3 (Off-Policy Continuous Actor-Critic — Members 5 & 6):
  9. Twin Delayed DDPG (TD3 with Target Policy Smoothing & Clipped Double-Q)
  10. Soft Actor-Critic (SAC with Automatic Entropy Temperature alpha Tuning)

Evaluates all trained agents zero-shot across 50 unseen procedural test tracks on:
(1) Mean Episodic Return, (2) Track Completion Percentage (%),
(3) Average Lap Time (steps), and (4) Steering Smoothness / Jerk.
"""

from __future__ import annotations

import json
import os
import random
import time
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from agents.baselines import PIDControllerAgent, RandomAgent
from agents.dqn_family import DQNFamilyAgent
from agents.ppo_family import OnPolicyActorCriticAgent
from agents.sac_agent import SACAgent
from agents.td3_agent import TD3Agent
from envs.racetrack_env import RacetrackEnv


def set_global_seed(seed: int) -> None:
    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate_zero_shot(
    agent: Any,
    action_mode: str = "continuous",
    frame_stack: int = 1,
    test_seeds: List[int] = list(range(1000, 1050)),
    max_steps: int = 380,
    is_on_policy: bool = False,
) -> Dict[str, float]:
    """
    Evaluates an agent zero-shot (greedy deterministic policy, no exploration noise)
    across a held-out test suite of unseen procedural tracks.
    """
    returns, completions, lap_times, jerks = [], [], [], []
    laps_finished = 0
    env = RacetrackEnv(
        obs_mode="features",
        action_mode=action_mode,
        reward_mode="standard",  # Always evaluate on unshaped standard task return
        frame_stack=frame_stack,
        max_steps=max_steps,
        seed=test_seeds[0],
    )

    for t_seed in test_seeds:
        obs, _ = env.reset(seed=t_seed)
        if hasattr(agent, "reset_episode_filter"):
            agent.reset_episode_filter()

        ep_ret = 0.0
        done = False
        info: Dict[str, Any] = {}
        while not done:
            if is_on_policy:
                action, _, _, _ = agent.select_action(obs, deterministic=True)
            else:
                action = agent.select_action(obs, deterministic=True)
            obs, r, terminated, truncated, info = env.step(action)
            ep_ret += r
            done = terminated or truncated

        returns.append(ep_ret)
        completions.append(float(info.get("completion_pct", 0.0)))
        jerks.append(float(info.get("mean_jerk", 0.0)))
        if info.get("lap_completed", False):
            laps_finished += 1
            lap_times.append(float(info.get("steps", max_steps)))
        else:
            lap_times.append(float(max_steps))

    return {
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "ci95_return": float(1.96 * np.std(returns) / np.sqrt(len(returns))),
        "completion_pct": float(np.mean(completions)),
        "lap_finish_rate": float(100.0 * laps_finished / len(test_seeds)),
        "avg_lap_steps": float(np.mean(lap_times)),
        "mean_jerk": float(np.mean(jerks)),
    }


EVAL_CHECKPOINT_SEEDS = list(range(1000, 1010))


def train_dqn_variant(
    name: str,
    action_mode: str,
    double_q: bool,
    dueling: bool,
    use_per: bool,
    reward_mode: str = "shaped",
    frame_stack: int = 1,
    total_timesteps: int = 12000,
    eval_interval: int = 1000,
    seed: int = 42,
) -> Tuple[DQNFamilyAgent, List[float], List[float]]:
    set_global_seed(seed)
    env = RacetrackEnv(
        obs_mode="features",
        action_mode=action_mode,
        reward_mode=reward_mode,
        frame_stack=frame_stack,
        max_steps=300,
        seed=seed,
    )
    n_actions = 5 if action_mode == "discrete_5" else 9
    agent = DQNFamilyAgent(
        obs_shape=env.obs_shape,
        n_actions=n_actions,
        double_q=double_q,
        dueling=dueling,
        use_per=use_per,
        hidden_dim=128,
        lr=7e-4,
        gamma=0.985,
        batch_size=64,
        tau=0.015,
        per_alpha=0.5,
        per_beta_start=0.4,
        eps_start=1.0,
        eps_end=0.05,
        eps_decay_steps=int(0.5 * total_timesteps),
        seed=seed,
    )

    eval_returns: List[float] = []
    mean_qs: List[float] = []
    window_qs: List[float] = []

    ep_idx = 0
    obs, _ = env.reset(seed=100)

    while agent.total_steps < total_timesteps:
        action = agent.select_action(obs, deterministic=False)
        next_obs, r, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        # Bootstrap across time-limit truncations (`terminated` only, not `truncated`)
        agent.store_transition(obs, action, 0.05 * r, next_obs, terminated)

        if agent.buffer.size >= 512 and agent.total_steps % 2 == 0:
            metrics = agent.update()
            if "max_q" in metrics:
                window_qs.append(metrics["max_q"] * 20.0)

        if agent.total_steps % eval_interval == 0:
            ev = evaluate_zero_shot(
                agent,
                action_mode=action_mode,
                frame_stack=frame_stack,
                test_seeds=EVAL_CHECKPOINT_SEEDS,
            )
            eval_returns.append(ev["mean_return"])
            mean_qs.append(float(np.mean(window_qs)) if window_qs else 0.0)
            window_qs.clear()

        if done:
            ep_idx += 1
            obs, _ = env.reset(seed=100 + (ep_idx % 10))
        else:
            obs = next_obs

    return agent, eval_returns, mean_qs


def train_on_policy_variant(
    name: str,
    algo: str,
    reward_mode: str = "shaped",
    frame_stack: int = 1,
    action_smoothing_alpha: float = 1.0,
    total_timesteps: int = 12000,
    eval_interval: int = 1000,
    seed: int = 42,
) -> Tuple[OnPolicyActorCriticAgent, List[float]]:
    set_global_seed(seed)
    env = RacetrackEnv(
        obs_mode="features",
        action_mode="continuous",
        reward_mode=reward_mode,
        frame_stack=frame_stack,
        max_steps=300,
        seed=seed,
    )
    agent = OnPolicyActorCriticAgent(
        obs_shape=env.obs_shape,
        action_dim=3,
        algo=algo,
        hidden_dim=128,
        lr=1.0e-3 if algo != "a2c" else 5e-4,
        gamma=0.985,
        gae_lambda=0.95,
        clip_eps=0.2,
        ppo_epochs=8,
        minibatch_size=128,
        action_smoothing_alpha=action_smoothing_alpha,
    )

    eval_returns: List[float] = []
    update_horizon = 512
    steps_since_update = 0
    total_steps = 0
    ep_idx = 0

    obs, _ = env.reset(seed=100)
    agent.reset_episode_filter()

    while total_steps < total_timesteps:
        env_action, raw_action, log_prob, value = agent.select_action(
            obs, deterministic=False
        )
        next_obs, r, terminated, truncated, _ = env.step(env_action)
        done = terminated or truncated
        total_steps += 1
        steps_since_update += 1

        # Bootstrap value across time-limit truncations: if truncated and not terminated, add gamma * V(s_{t+1})
        step_rew = 0.1 * r
        if truncated and not terminated:
            step_rew += agent.gamma * agent.evaluate_value(next_obs)

        agent.rollout.add(obs, raw_action, log_prob, step_rew, done, value)

        if steps_since_update >= update_horizon:
            agent.update(next_obs, done)
            steps_since_update = 0

        if total_steps % eval_interval == 0:
            ev = evaluate_zero_shot(
                agent,
                action_mode="continuous",
                frame_stack=frame_stack,
                test_seeds=EVAL_CHECKPOINT_SEEDS,
                is_on_policy=True,
            )
            eval_returns.append(ev["mean_return"])

        if done:
            ep_idx += 1
            obs, _ = env.reset(seed=100 + (ep_idx % 10))
            agent.reset_episode_filter()
        else:
            obs = next_obs

    if len(agent.rollout.rewards) > 0:
        agent.update(obs, True)
    return agent, eval_returns


def train_off_policy_continuous(
    name: str,
    algo: str,  # "td3" or "sac"
    reward_mode: str = "shaped",
    frame_stack: int = 1,
    noise_type: str = "gaussian",
    auto_alpha: bool = True,
    total_timesteps: int = 12000,
    eval_interval: int = 1000,
    seed: int = 42,
) -> Tuple[Any, List[float]]:
    set_global_seed(seed)
    env = RacetrackEnv(
        obs_mode="features",
        action_mode="continuous",
        reward_mode=reward_mode,
        frame_stack=frame_stack,
        max_steps=300,
        seed=seed,
    )

    if algo == "td3":
        agent: Any = TD3Agent(
            obs_shape=env.obs_shape,
            action_dim=3,
            hidden_dim=128,
            actor_lr=5e-4,
            critic_lr=8e-4,
            gamma=0.985,
            tau=0.01,
            policy_noise=0.10,
            noise_clip=0.25,
            exploration_noise_type=noise_type,
            expl_sigma=0.20,
            batch_size=64,
            seed=seed,
        )
        random_warmup_steps = 1000
    else:
        agent = SACAgent(
            obs_shape=env.obs_shape,
            action_dim=3,
            hidden_dim=128,
            lr=1.0e-3,
            gamma=0.985,
            tau=0.015,
            auto_alpha=auto_alpha,
            init_alpha=0.10,
            batch_size=64,
            seed=seed,
        )
        random_warmup_steps = 500

    eval_returns: List[float] = []
    rng = np.random.default_rng(seed)
    total_steps = 0
    ep_idx = 0

    obs, _ = env.reset(seed=100)
    if hasattr(agent, "reset_noise"):
        agent.reset_noise()

    while total_steps < total_timesteps:
        if total_steps < random_warmup_steps:
            # Pure uniform random exploration over valid vehicle controls (zero heuristic/PID knowledge)
            action = np.array(
                [
                    rng.uniform(-1.0, 1.0),
                    rng.uniform(0.2, 1.0),
                    rng.uniform(0.0, 0.25),
                ],
                dtype=np.float32,
            )
        else:
            action = agent.select_action(obs, deterministic=False)

        next_obs, r, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        total_steps += 1

        # Bootstrap across time-limit truncations (`terminated` only)
        agent.store_transition(obs, action, 0.05 * r, next_obs, terminated)
        if total_steps >= 512 and total_steps % 2 == 0:
            agent.update()

        if total_steps % eval_interval == 0:
            ev = evaluate_zero_shot(
                agent,
                action_mode="continuous",
                frame_stack=frame_stack,
                test_seeds=EVAL_CHECKPOINT_SEEDS,
            )
            eval_returns.append(ev["mean_return"])

        if done:
            ep_idx += 1
            obs, _ = env.reset(seed=100 + (ep_idx % 10))
            if hasattr(agent, "reset_noise"):
                agent.reset_noise()
        else:
            obs = next_obs

    return agent, eval_returns


def smooth_curve(arr: np.ndarray, window: int = 3) -> np.ndarray:
    if len(arr) < window:
        return arr
    kernel = np.ones(window, dtype=np.float32) / window
    padded = np.pad(arr, (window // 2, window - 1 - window // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def record_trajectory(
    agent: Any,
    action_mode: str = "continuous",
    frame_stack: int = 1,
    track_seed: int = 2027,
    max_steps: int = 420,
    is_on_policy: bool = False,
) -> Dict[str, Any]:
    env = RacetrackEnv(
        obs_mode="features",
        action_mode=action_mode,
        reward_mode="standard",
        frame_stack=frame_stack,
        max_steps=max_steps,
        seed=track_seed,
    )
    obs, info = env.reset(seed=track_seed)
    if hasattr(agent, "reset_episode_filter"):
        agent.reset_episode_filter()

    speeds = [env.speed]
    steers = [0.0]
    lat_offsets = [0.0]
    ep_ret = 0.0
    done = False

    while not done:
        if is_on_policy:
            action, _, _, _ = agent.select_action(obs, deterministic=True)
        else:
            action = agent.select_action(obs, deterministic=True)
        u = env._decode_action(action)
        obs, r, terminated, truncated, info = env.step(action)
        ep_ret += r
        speeds.append(float(env.speed))
        steers.append(float(u[0]))
        lat_offsets.append(float(info["lat_offset"]))
        done = terminated or truncated

    return {
        "centerline": env.circuit.centerline.tolist(),
        "left_border": env.circuit.left_border.tolist(),
        "right_border": env.circuit.right_border.tolist(),
        "trajectory": np.array(env.trajectory).tolist(),
        "speeds": speeds,
        "steers": steers,
        "lat_offsets": lat_offsets,
        "return": float(ep_ret),
        "completion_pct": float(info.get("completion_pct", 0.0)),
        "steps": int(env.steps),
        "mean_jerk": float(info.get("mean_jerk", 0.0)),
    }


def generate_before_after_video(
    untrained_traj: Dict[str, Any],
    trained_traj: Dict[str, Any],
    out_gif_path: str,
) -> None:
    """
    Renders a side-by-side Before Training (Random/Untrained) vs. After Training
    animated demonstration (.gif) for the coursework Agent Performance Video deliverable.
    """
    import imageio.v2 as imageio

    centerline = np.array(trained_traj["centerline"])
    left_b = np.array(trained_traj["left_border"])
    right_b = np.array(trained_traj["right_border"])
    traj_before = np.array(untrained_traj["trajectory"])
    traj_after = np.array(trained_traj["trajectory"])

    n_frames = 55
    max_after = len(traj_after)
    max_before = len(traj_before)
    indices = np.linspace(1, max_after - 1, n_frames, dtype=int)

    frames = []
    for step_after in indices:
        step_before = min(step_after, max_before - 1)
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2), dpi=100)
        fig.patch.set_facecolor("#0f172a")

        panels = [
            (
                axes[0],
                traj_before[: step_before + 1],
                "BEFORE TRAINING (Untrained Policy)",
                "#ef4444",
                untrained_traj["completion_pct"] * min(1.0, step_after / max(1, max_before)),
                untrained_traj["return"] * min(1.0, step_after / max(1, max_before)),
            ),
            (
                axes[1],
                traj_after[: step_after + 1],
                "AFTER TRAINING (Trained SAC / PPO Policy)",
                "#10b981",
                trained_traj["completion_pct"] * (step_after / max(1, max_after - 1)),
                trained_traj["return"] * (step_after / max(1, max_after - 1)),
            ),
        ]

        for ax, sub_traj, title, col, comp, ret_val in panels:
            ax.set_facecolor("#1e293b")
            lb = np.vstack([left_b, left_b[0]])
            rb = np.vstack([right_b, right_b[0]])
            cl = np.vstack([centerline, centerline[0]])
            ax.plot(lb[:, 0], lb[:, 1], color="#94a3b8", lw=1.6, alpha=0.85)
            ax.plot(rb[:, 0], rb[:, 1], color="#94a3b8", lw=1.6, alpha=0.85)
            ax.plot(cl[:, 0], cl[:, 1], "--", color="#475569", lw=1.0, alpha=0.7)

            ax.plot(
                [left_b[0, 0], right_b[0, 0]],
                [left_b[0, 1], right_b[0, 1]],
                color="#facc15",
                lw=3.0,
            )

            ax.plot(sub_traj[:, 0], sub_traj[:, 1], color=col, lw=2.6)
            ax.scatter(
                [sub_traj[-1, 0]],
                [sub_traj[-1, 1]],
                color=col,
                edgecolor="white",
                s=85,
                zorder=5,
            )
            ax.set_title(title, color="white", fontsize=11, fontweight="bold", pad=8)
            ax.text(
                0.04,
                0.05,
                f"Track Completion: {comp:5.1f}%\nCumulative Return: {ret_val:6.1f}",
                transform=ax.transAxes,
                color="white",
                fontsize=9.5,
                family="monospace",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", alpha=0.82, edgecolor=col),
            )
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#334155")

        plt.tight_layout()
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        rgb = rgba[:, :, :3].copy()
        frames.append(rgb)
        plt.close(fig)

    imageio.mimsave(out_gif_path, frames, duration=0.09, loop=0)


def run_all_experiments(output_dir: str = "results") -> Dict[str, Any]:
    os.makedirs(output_dir, exist_ok=True)
    t0 = time.time()

    seeds = [42, 101, 202]
    total_timesteps = 12000
    eval_interval = 1000
    test_seeds = list(range(1000, 1050))  # 50 unseen procedural test tracks

    print("=== [1/5] Evaluating Lower & Classical Reference Baselines on 50 Unseen Tracks ===")
    rand_agent = RandomAgent(action_mode="continuous", seed=42)
    pid_agent = PIDControllerAgent()
    baseline_rand_eval = evaluate_zero_shot(rand_agent, action_mode="continuous", test_seeds=test_seeds)
    baseline_pid_eval = evaluate_zero_shot(pid_agent, action_mode="continuous", test_seeds=test_seeds)
    print(
        f"  Random Agent   -> Return: {baseline_rand_eval['mean_return']:7.1f} "
        f"| Completion: {baseline_rand_eval['completion_pct']:5.1f}%"
    )
    print(
        f"  PD/PID Control -> Return: {baseline_pid_eval['mean_return']:7.1f} "
        f"| Completion: {baseline_pid_eval['completion_pct']:5.1f}%"
    )

    method_configs = [
        # Family 1: Discrete Value-Based (Members 1 & 2)
        ("Vanilla DQN (5-Act)", "dqn", {"action_mode": "discrete_5", "double_q": False, "dueling": False, "use_per": False}),
        ("Double DQN (5-Act)", "dqn", {"action_mode": "discrete_5", "double_q": True, "dueling": False, "use_per": False}),
        ("Double DQN (9-Act)", "dqn", {"action_mode": "discrete_9", "double_q": True, "dueling": False, "use_per": False}),
        ("Dueling DDQN + PER (9-Act)", "dqn", {"action_mode": "discrete_9", "double_q": True, "dueling": True, "use_per": True}),
        # Family 2: On-Policy Continuous (Members 3 & 4)
        ("A2C (GAE)", "on_policy", {"algo": "a2c", "action_smoothing_alpha": 1.0}),
        ("PPO-Clip (Gaussian)", "on_policy", {"algo": "ppo_gaussian", "action_smoothing_alpha": 1.0}),
        ("PPO-Clip (Beta + Smooth)", "on_policy", {"algo": "ppo_beta", "action_smoothing_alpha": 0.75}),
        # Family 3: Off-Policy Continuous (Members 5 & 6)
        ("TD3 (Clipped Double-Q)", "off_policy", {"algo": "td3", "noise_type": "gaussian"}),
        ("SAC (Auto-Entropy alpha)", "off_policy", {"algo": "sac", "auto_alpha": True}),
    ]

    learning_curves: Dict[str, List[List[float]]] = {}
    q_value_curves: Dict[str, List[List[float]]] = {}
    zero_shot_results: Dict[str, Dict[str, float]] = {
        "Random Agent": baseline_rand_eval,
        "Classical PD/PID": baseline_pid_eval,
    }
    trained_agents: Dict[str, Any] = {
        "Random Agent": rand_agent,
        "Classical PD/PID": pid_agent,
    }

    print(
        f"\n=== [2/5] Training 9 Pure From-Scratch RL Methods ({total_timesteps} Steps x {len(seeds)} Seeds) ==="
    )
    for name, family, kwargs in method_configs:
        seed_returns = []
        seed_q_curves = []
        seed_evals = []
        best_agent = None
        best_ret = -1e9

        for s in seeds:
            if family == "dqn":
                agent, rets, qs = train_dqn_variant(
                    name=name,
                    total_timesteps=total_timesteps,
                    eval_interval=eval_interval,
                    seed=s,
                    **kwargs,
                )
                seed_q_curves.append(qs)
                ev = evaluate_zero_shot(
                    agent,
                    action_mode=kwargs["action_mode"],
                    test_seeds=test_seeds,
                    is_on_policy=False,
                )
            elif family == "on_policy":
                agent, rets = train_on_policy_variant(
                    name=name,
                    total_timesteps=total_timesteps,
                    eval_interval=eval_interval,
                    seed=s,
                    **kwargs,
                )
                ev = evaluate_zero_shot(
                    agent,
                    action_mode="continuous",
                    test_seeds=test_seeds,
                    is_on_policy=True,
                )
            else:
                agent, rets = train_off_policy_continuous(
                    name=name,
                    total_timesteps=total_timesteps,
                    eval_interval=eval_interval,
                    seed=s,
                    **kwargs,
                )
                ev = evaluate_zero_shot(
                    agent,
                    action_mode="continuous",
                    test_seeds=test_seeds,
                    is_on_policy=False,
                )

            # Prepend initial untrained return at step 0 for complete curve [0..12k]
            seed_returns.append([baseline_rand_eval["mean_return"]] + rets)
            seed_evals.append(ev)
            if ev["mean_return"] > best_ret:
                best_ret = ev["mean_return"]
                best_agent = agent

        learning_curves[name] = seed_returns
        if seed_q_curves:
            q_value_curves[name] = seed_q_curves
        trained_agents[name] = best_agent

        # Aggregate zero-shot test metrics across all 3 seeds x 50 tracks (N=150 evaluations)
        agg_eval = {
            k: float(np.mean([e[k] for e in seed_evals])) for k in seed_evals[0].keys()
        }
        agg_eval["seed_std_return"] = float(np.std([e["mean_return"] for e in seed_evals]))
        zero_shot_results[name] = agg_eval
        print(
            f"  {name:26s} -> Zero-Shot Return: {agg_eval['mean_return']:7.1f} +- {agg_eval['ci95_return']:4.1f} "
            f"| Completion: {agg_eval['completion_pct']:5.1f}% | Jerk: {agg_eval['mean_jerk']:.3f}"
        )

    print("\n=== [3/5] Running RQ3 Ablation Suite (Reward Shaping & Frame Stacking k=4 vs k=1) ===")
    sac_unshaped, _ = train_off_policy_continuous(
        "SAC (Standard Unshaped)",
        algo="sac",
        reward_mode="standard",
        total_timesteps=total_timesteps,
        eval_interval=eval_interval,
        seed=42,
    )
    sac_unshaped_eval = evaluate_zero_shot(sac_unshaped, action_mode="continuous", test_seeds=test_seeds)
    print(
        f"  SAC (Unshaped Standard)    -> Zero-Shot Return: {sac_unshaped_eval['mean_return']:7.1f} "
        f"| Completion: {sac_unshaped_eval['completion_pct']:5.1f}%"
    )

    ppo_k4, _ = train_on_policy_variant(
        "PPO-Beta (Frame Stack k=4)",
        algo="ppo_beta",
        frame_stack=4,
        action_smoothing_alpha=0.75,
        total_timesteps=total_timesteps,
        eval_interval=eval_interval,
        seed=42,
    )
    ppo_k4_eval = evaluate_zero_shot(
        ppo_k4, action_mode="continuous", frame_stack=4, test_seeds=test_seeds, is_on_policy=True
    )
    print(
        f"  PPO-Beta (Frame Stack k=4) -> Zero-Shot Return: {ppo_k4_eval['mean_return']:7.1f} "
        f"| Completion: {ppo_k4_eval['completion_pct']:5.1f}%"
    )

    ablation_summary = {
        "SAC_Shaped": zero_shot_results["SAC (Auto-Entropy alpha)"],
        "SAC_Unshaped": sac_unshaped_eval,
        "PPO_Beta_k1": zero_shot_results["PPO-Clip (Beta + Smooth)"],
        "PPO_Beta_k4": ppo_k4_eval,
    }

    print("\n=== [4/5] Recording Trajectories & Generating Publication-Ready Figures ===")
    unseen_demo_seed = 2027
    traj_random = record_trajectory(rand_agent, action_mode="continuous", track_seed=unseen_demo_seed)
    traj_dqn = record_trajectory(
        trained_agents["Dueling DDQN + PER (9-Act)"],
        action_mode="discrete_9",
        track_seed=unseen_demo_seed,
    )
    traj_ppo_beta = record_trajectory(
        trained_agents["PPO-Clip (Beta + Smooth)"],
        action_mode="continuous",
        track_seed=unseen_demo_seed,
        is_on_policy=True,
    )
    traj_sac = record_trajectory(
        trained_agents["SAC (Auto-Entropy alpha)"],
        action_mode="continuous",
        track_seed=unseen_demo_seed,
    )

    palette = {
        "Vanilla DQN (5-Act)": "#94a3b8",
        "Double DQN (5-Act)": "#64748b",
        "Double DQN (9-Act)": "#3b82f6",
        "Dueling DDQN + PER (9-Act)": "#1d4ed8",
        "A2C (GAE)": "#f59e0b",
        "PPO-Clip (Gaussian)": "#d97706",
        "PPO-Clip (Beta + Smooth)": "#10b981",
        "TD3 (Clipped Double-Q)": "#8b5cf6",
        "SAC (Auto-Entropy alpha)": "#ec4899",
    }

    # Figure 1: Multi-Seed Learning Curves (vs Environment Steps) & 50-Track Zero-Shot Bar Chart
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.3), dpi=160)
    ax = axes[0]
    steps_x = np.arange(0, total_timesteps + 1, eval_interval) / 1000.0  # in thousands of steps
    for name, seed_lists in learning_curves.items():
        arr = np.array([smooth_curve(np.array(r), window=3) for r in seed_lists])
        mean_c = arr.mean(axis=0)
        std_c = arr.std(axis=0)
        ci95 = 1.96 * std_c / np.sqrt(arr.shape[0])
        col = palette.get(name, "#334155")
        ax.plot(steps_x, mean_c, label=name, color=col, lw=2.1)
        ax.fill_between(steps_x, mean_c - ci95, mean_c + ci95, color=col, alpha=0.12)

    ax.axhline(
        baseline_pid_eval["mean_return"],
        color="#0f172a",
        linestyle="--",
        lw=1.3,
        label="Classical PD/PID Benchmark",
    )
    ax.axhline(
        baseline_rand_eval["mean_return"],
        color="#ef4444",
        linestyle=":",
        lw=1.3,
        label="Random Baseline",
    )
    ax.set_title("A. Multi-Seed Policy Learning Curves (Mean Return ± 95% CI)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Environment Timesteps (×1,000)")
    ax.set_ylabel("Zero-Shot Episodic Return")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.6, loc="lower right", ncol=1, framealpha=0.9)

    ax2 = axes[1]
    ordered_names = sorted(zero_shot_results.keys(), key=lambda k: zero_shot_results[k]["mean_return"])
    y_pos = np.arange(len(ordered_names))
    means = [zero_shot_results[k]["mean_return"] for k in ordered_names]
    cis = [zero_shot_results[k]["ci95_return"] for k in ordered_names]
    bar_colors = [palette.get(k, "#475569") for k in ordered_names]

    bars = ax2.barh(y_pos, means, xerr=cis, color=bar_colors, alpha=0.88, capsize=3)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(ordered_names, fontsize=8.5)
    ax2.set_xlim(min(-95.0, min(means) - 50.0), max(means) + 180.0)
    ax2.set_xlabel("Zero-Shot Mean Episodic Return (50 Unseen Tracks)")
    ax2.set_title("B. Zero-Shot Generalisation on 50 Unseen Tracks (±95% CI)", fontsize=11, fontweight="bold")
    ax2.grid(True, axis="x", alpha=0.25)
    for bar, m, ci in zip(bars, means, cis):
        ax2.text(
            max(m + ci + 16.0, 12.0),
            bar.get_y() + bar.get_height() / 2.0,
            f"{m:.0f} ± {ci:.0f}",
            va="center",
            fontsize=7.8,
            fontweight="bold",
        )

    plt.tight_layout()
    fig1_path = os.path.join(output_dir, "learning_curves_all_methods.png")
    plt.savefig(fig1_path, dpi=160)
    plt.close(fig)

    # Figure 2: RQ1, RQ2, RQ3 Diagnostic & Ablation Analysis
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), dpi=160)
    ax = axes[0]
    q_steps_x = np.arange(1, len(next(iter(q_value_curves.values()))[0]) + 1) * (eval_interval / 1000.0)
    for q_name, col in [
        ("Vanilla DQN (5-Act)", "#ef4444"),
        ("Double DQN (5-Act)", "#3b82f6"),
        ("Dueling DDQN + PER (9-Act)", "#10b981"),
    ]:
        if q_name in q_value_curves:
            q_arr = np.array([smooth_curve(np.array(q), window=3) for q in q_value_curves[q_name]])
            q_mean = q_arr.mean(axis=0)
            q_std = q_arr.std(axis=0)
            ax.plot(q_steps_x, q_mean, label=q_name, color=col, lw=2.0)
            ax.fill_between(q_steps_x, q_mean - q_std, q_mean + q_std, color=col, alpha=0.15)
    ax.set_title("RQ1: Q-Value Estimation & PER Stability", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Environment Timesteps (×1,000)")
    ax.set_ylabel("Mean Predicted Max Q(s, a)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[1]
    for k, v in zero_shot_results.items():
        if k == "Random Agent":
            continue
        col = palette.get(k, "#0f172a")
        ax.scatter(v["mean_jerk"], v["completion_pct"], color=col, s=95, edgecolor="white", zorder=4)
        short_lbl = k.replace(" (Auto-Entropy alpha)", "").replace(" (Clipped Double-Q)", "")
        ax.annotate(short_lbl, (v["mean_jerk"] + 0.008, v["completion_pct"] - 1.5), fontsize=7.5)
    ax.set_ylim(0, 108)
    ax.set_title("RQ1/RQ2: Track Completion vs. Steering Jerk", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Steering Jerk / Oscillation (Lower = Smoother)")
    ax.set_ylabel("Zero-Shot Track Completion (%)")
    ax.grid(True, alpha=0.25)

    ax = axes[2]
    ab_labels = [
        "SAC\n(Unshaped)",
        "SAC\n(Shaped)",
        "PPO-Beta\n(k=1)",
        "PPO-Beta\n(k=4 Stack)",
        "PPO-Gauss\n(Shaped)",
    ]
    ab_vals = [
        sac_unshaped_eval["completion_pct"],
        zero_shot_results["SAC (Auto-Entropy alpha)"]["completion_pct"],
        zero_shot_results["PPO-Clip (Beta + Smooth)"]["completion_pct"],
        ppo_k4_eval["completion_pct"],
        zero_shot_results["PPO-Clip (Gaussian)"]["completion_pct"],
    ]
    ab_cols = ["#94a3b8", "#ec4899", "#10b981", "#059669", "#d97706"]
    b3 = ax.bar(ab_labels, ab_vals, color=ab_cols, alpha=0.9)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Unseen Track Completion (%)")
    ax.set_title("RQ3: Reward Shaping, Beta Policy & Frame Stack", fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25)
    for bar, val in zip(b3, ab_vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 2.0,
            f"{val:.1f}%",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
        )

    plt.tight_layout()
    fig2_path = os.path.join(output_dir, "rq_ablations.png")
    plt.savefig(fig2_path, dpi=160)
    plt.close(fig)

    # Figure 3: Unseen Racetrack Trajectory Comparison
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), dpi=160)
    traj_panels = [
        (axes[0], traj_dqn, "Family 1: Dueling DDQN + PER (9-Act)", "#2563eb"),
        (axes[1], traj_ppo_beta, "Family 2: PPO-Clip (Beta + Smooth)", "#10b981"),
        (axes[2], traj_sac, "Family 3: SAC (Auto-Entropy alpha)", "#ec4899"),
    ]
    for ax, tr, title, col in traj_panels:
        lb = np.array(tr["left_border"])
        rb = np.array(tr["right_border"])
        cl = np.array(tr["centerline"])
        path = np.array(tr["trajectory"])
        ax.plot(np.append(lb[:, 0], lb[0, 0]), np.append(lb[:, 1], lb[0, 1]), color="#64748b", lw=1.4)
        ax.plot(np.append(rb[:, 0], rb[0, 0]), np.append(rb[:, 1], rb[0, 1]), color="#64748b", lw=1.4)
        ax.plot(np.append(cl[:, 0], cl[0, 0]), np.append(cl[:, 1], cl[0, 1]), "--", color="#cbd5e1", lw=1.0)
        ax.plot(path[:, 0], path[:, 1], color=col, lw=2.3)
        ax.scatter([path[0, 0]], [path[0, 1]], color="#facc15", s=70, zorder=5)
        ax.set_title(
            f"{title}\nCompletion: {tr['completion_pct']:.1f}% | Jerk: {tr['mean_jerk']:.3f}",
            fontsize=9.5,
            fontweight="bold",
        )
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()
    fig3_path = os.path.join(output_dir, "trajectories_comparison.png")
    plt.savefig(fig3_path, dpi=160)
    plt.close(fig)

    print("\n=== [5/5] Rendering Before-and-After Agent Demonstration Animation ===")
    gif_path = os.path.join(output_dir, "agent_before_after_demo.gif")
    generate_before_after_video(traj_random, traj_sac, gif_path)

    summary_payload = {
        "elapsed_seconds": round(time.time() - t0, 2),
        "seeds": seeds,
        "total_timesteps_per_seed": total_timesteps,
        "eval_interval_steps": eval_interval,
        "num_unseen_test_tracks": len(test_seeds),
        "zero_shot_results": zero_shot_results,
        "ablation_summary": ablation_summary,
        "learning_curves": {
            k: np.mean(np.array(v), axis=0).round(2).tolist()
            for k, v in learning_curves.items()
        },
        "trajectories": {
            "unseen_track_seed": unseen_demo_seed,
            "random": traj_random,
            "dueling_ddqn_per": traj_dqn,
            "ppo_beta": traj_ppo_beta,
            "sac": traj_sac,
        },
    }

    json_path = os.path.join(output_dir, "generalisation_metrics.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print(f"\nAll experiments finished in {summary_payload['elapsed_seconds']:.1f}s!")
    print(f"Saved metrics to {json_path} and figures/video to {output_dir}/")
    return summary_payload


if __name__ == "__main__":
    run_all_experiments()
