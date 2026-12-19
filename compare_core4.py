"""
Core-4 Focused Benchmark & Comparison Script
CM52074: Reinforcement Learning 1 — Function-Approximated RL Project

Compares ONLY the 4 core methods discussed by the group:
1. Classical PD/PID Controller (Non-RL Engineering Baseline)
2. Double DQN (9-Action Discrete Value-Based RL — Week 8, Slide 54)
3. PPO-Clip (Gaussian) (On-Policy Continuous Actor-Critic — Week 10, Slides 32-47)
4. Soft Actor-Critic / SAC (Off-Policy Max-Entropy Actor-Critic — Week 10, Slides 22-30)

All RL agents are trained from scratch with a fair fixed environment timestep budget
(`total_timesteps = 12,000` per seed across 3 seeds, zero heuristic/PID warmups,
proper time-limit truncation bootstrapping) and evaluated zero-shot on 50 unseen
procedural circuits (seeds 1000..1049) using the unshaped standard task reward.

Usage:
    python compare_core4.py
    python compare_core4.py --timesteps 12000 --seeds 42 101 202
    python compare_core4.py --only sac        # run a single method & cache it
    python compare_core4.py --only plot       # merge cached results & render figures
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from agents.baselines import PIDControllerAgent
from train_and_evaluate import (
    evaluate_zero_shot,
    record_trajectory,
    train_dqn_variant,
    train_off_policy_continuous,
    train_on_policy_variant,
)

PALETTE = {
    "Classical PD/PID": "#475569",
    "Double DQN (9-Act)": "#2563EB",
    "PPO-Clip (Gaussian)": "#059669",
    "SAC (Auto-Alpha)": "#D97706",
}

METHOD_ORDER = [
    ("pid", "Classical PD/PID", "continuous", False),
    ("ddqn", "Double DQN (9-Act)", "discrete_9", False),
    ("ppo", "PPO-Clip (Gaussian)", "continuous", True),
    ("sac", "SAC (Auto-Alpha)", "continuous", False),
]


def plot_learning_curves(
    eval_steps: List[int],
    curves: Dict[str, List[List[float]]],
    pid_return: float,
    out_path: str,
) -> None:
    fig, ax = plt.subplots(figsize=(8.6, 4.8), dpi=160)
    ax.axhline(
        pid_return,
        color=PALETTE["Classical PD/PID"],
        linestyle="--",
        linewidth=2.0,
        label=f"Classical PD/PID Baseline ({pid_return:.1f})",
        zorder=2,
    )

    for label, seed_curves in curves.items():
        arr = np.asarray(seed_curves, dtype=np.float32)  # (n_seeds, n_evals)
        mean = arr.mean(axis=0)
        std = arr.std(axis=0)
        color = PALETTE[label]
        ax.plot(eval_steps, mean, marker="o", markersize=4, linewidth=2.3, color=color, label=label, zorder=3)
        ax.fill_between(eval_steps, mean - std, mean + std, color=color, alpha=0.16, zorder=1)

    ax.set_title("Core-4 Comparison: Zero-Shot Return vs. Environment Steps", fontsize=12.5, fontweight="bold", pad=10)
    ax.set_xlabel("Training Environment Steps (per seed)", fontsize=10.5)
    ax.set_ylabel("Zero-Shot Return (10 Unseen Eval Tracks)", fontsize=10.5)
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(loc="lower right", frameon=True, fontsize=9.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_comparison_bars(results: Dict[str, Dict[str, float]], out_path: str) -> None:
    labels = list(results.keys())
    colors = [PALETTE[k] for k in labels]
    x = np.arange(len(labels))

    metrics = [
        ("mean_return", "ci95_return", "Zero-Shot Return\n(Higher is Better)"),
        ("completion_pct", None, "Track Completion (%)\n(Higher is Better)"),
        ("mean_jerk", None, "Steering Jerk\n(Lower = Smoother)"),
        ("avg_lap_steps", None, "Avg Lap Steps\n(Lower = Faster)"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(14.5, 4.1), dpi=160)
    for ax, (key, err_key, title) in zip(axes, metrics):
        vals = [results[k][key] for k in labels]
        errs = [results[k][err_key] for k in labels] if err_key else None
        bars = ax.bar(x, vals, color=colors, width=0.62, yerr=errs, capsize=4, edgecolor="#0f172a", linewidth=0.5)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels([l.replace(" ", "\n") for l in labels], fontsize=8.0)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        vmax = max(v + (e if errs else 0.0) for v, e in zip(vals, errs if errs else [0.0] * len(vals)))
        vmin = min(0.0, min(vals))
        span = max(vmax - vmin, 1e-6)
        ax.set_ylim(vmin, vmax + span * 0.22)
        offset = span * 0.035
        for idx_b, (b, v) in enumerate(zip(bars, vals)):
            err_pad = errs[idx_b] if errs else 0.0
            fmt = f"{v:.1f}" if key != "mean_jerk" else f"{v:.3f}"
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                v + err_pad + offset,
                fmt,
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
            )

    fig.suptitle("Core-4 Zero-Shot Generalisation Benchmark (50 Unseen Tracks)", fontsize=12.5, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_trajectories(trajectories: Dict[str, Dict[str, Any]], track_seed: int, out_path: str) -> None:
    first_traj = next(iter(trajectories.values()))
    centerline = np.asarray(first_traj["centerline"], dtype=np.float32)
    left_b = np.asarray(first_traj["left_border"], dtype=np.float32)
    right_b = np.asarray(first_traj["right_border"], dtype=np.float32)

    fig, axes = plt.subplots(2, 2, figsize=(10.4, 8.6), dpi=160)
    for ax, (label, traj) in zip(axes.flat, trajectories.items()):
        ax.plot(np.append(left_b[:, 0], left_b[0, 0]), np.append(left_b[:, 1], left_b[0, 1]), color="#334155", linewidth=1.2)
        ax.plot(np.append(right_b[:, 0], right_b[0, 0]), np.append(right_b[:, 1], right_b[0, 1]), color="#334155", linewidth=1.2)
        ax.plot(np.append(centerline[:, 0], centerline[0, 0]), np.append(centerline[:, 1], centerline[0, 1]), color="#94a3b8", linestyle="--", linewidth=0.8)

        pts = np.asarray(traj["trajectory"], dtype=np.float32)
        xs, ys = pts[:, 0], pts[:, 1]
        ax.plot(xs, ys, color=PALETTE[label], linewidth=2.2, label=label)
        ax.scatter([xs[0]], [ys[0]], color="#16a34a", s=42, zorder=5, label="Start")
        ax.scatter([xs[-1]], [ys[-1]], color="#dc2626", s=38, marker="X", zorder=5, label="End")

        ret = traj.get("return", 0.0)
        comp = traj.get("completion_pct", 0.0)
        jerk = traj.get("mean_jerk", 0.0)
        ax.set_title(f"{label}\nRet: {ret:.1f} | Comp: {comp:.1f}% | Jerk: {jerk:.3f}", fontsize=10.2, fontweight="bold")
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["bottom"].set_visible(False)
        ax.spines["left"].set_visible(False)

    fig.suptitle(f"Core-4 Driving Trajectories on Unseen Circuit (seed={track_seed})", fontsize=12.5, fontweight="bold", y=0.99)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_method(
    key: str,
    label: str,
    action_mode: str,
    is_on_policy: bool,
    args: argparse.Namespace,
    test_seeds: List[int],
) -> Dict[str, Any]:
    t0 = time.time()
    if key == "pid":
        print(f"=== Evaluating {label} ({len(test_seeds)} Unseen Tracks) ===")
        pid = PIDControllerAgent()
        ev = evaluate_zero_shot(pid, action_mode="continuous", test_seeds=test_seeds)
        traj = record_trajectory(pid, action_mode="continuous", track_seed=args.traj_seed)
        print(
            f"  {label:20s} -> Return: {ev['mean_return']:7.1f} | "
            f"Comp: {ev['completion_pct']:5.1f}% | Jerk: {ev['mean_jerk']:.3f}"
        )
        return {
            "key": key,
            "label": label,
            "elapsed_seconds": round(time.time() - t0, 2),
            "result": ev,
            "curves": None,
            "seed_evals": [ev],
            "trajectory": traj,
        }

    print(f"=== Training {label} ({args.timesteps} steps x {len(args.seeds)} seeds) ===")
    seed_evals: List[Dict[str, float]] = []
    seed_curves: List[List[float]] = []
    best_agent = None
    best_ret = -1e9

    for s in args.seeds:
        if key == "ddqn":
            agent, curve, _ = train_dqn_variant(
                label,
                action_mode="discrete_9",
                double_q=True,
                dueling=False,
                use_per=False,
                total_timesteps=args.timesteps,
                eval_interval=args.eval_interval,
                seed=s,
            )
        elif key == "ppo":
            agent, curve = train_on_policy_variant(
                label,
                algo="ppo_gaussian",
                total_timesteps=args.timesteps,
                eval_interval=args.eval_interval,
                seed=s,
            )
        else:
            agent, curve = train_off_policy_continuous(
                label,
                algo="sac",
                auto_alpha=True,
                total_timesteps=args.timesteps,
                eval_interval=args.eval_interval,
                seed=s,
            )

        ev = evaluate_zero_shot(
            agent,
            action_mode=action_mode,
            test_seeds=test_seeds,
            is_on_policy=is_on_policy,
        )
        print(
            f"    seed={s:3d} -> Return: {ev['mean_return']:7.1f} | "
            f"Comp: {ev['completion_pct']:5.1f}% | Jerk: {ev['mean_jerk']:.3f}"
        )
        seed_evals.append(ev)
        seed_curves.append(curve)
        if ev["mean_return"] > best_ret:
            best_ret = ev["mean_return"]
            best_agent = agent

    agg = {
        "mean_return": float(np.mean([e["mean_return"] for e in seed_evals])),
        "std_return": float(np.std([e["mean_return"] for e in seed_evals])),
        "ci95_return": float(np.mean([e["ci95_return"] for e in seed_evals])),
        "completion_pct": float(np.mean([e["completion_pct"] for e in seed_evals])),
        "lap_finish_rate": float(np.mean([e["lap_finish_rate"] for e in seed_evals])),
        "avg_lap_steps": float(np.mean([e["avg_lap_steps"] for e in seed_evals])),
        "mean_jerk": float(np.mean([e["mean_jerk"] for e in seed_evals])),
    }
    traj = record_trajectory(
        best_agent,
        action_mode=action_mode,
        track_seed=args.traj_seed,
        is_on_policy=is_on_policy,
    )
    print(
        f"  ==> {label:20s} MEAN -> Return: {agg['mean_return']:7.1f} +- {agg['std_return']:4.1f} | "
        f"Comp: {agg['completion_pct']:5.1f}% | Jerk: {agg['mean_jerk']:.3f}"
    )
    return {
        "key": key,
        "label": label,
        "elapsed_seconds": round(time.time() - t0, 2),
        "result": agg,
        "curves": seed_curves,
        "seed_evals": seed_evals,
        "trajectory": traj,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="CM52074 Core-4 Comparison Benchmark")
    parser.add_argument("--timesteps", type=int, default=12000, help="Training env steps per seed (default: 12000)")
    parser.add_argument("--eval-interval", type=int, default=1000, help="Eval checkpoint interval (default: 1000)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 101, 202], help="Random seeds")
    parser.add_argument("--test-tracks", type=int, default=50, help="Number of unseen test circuits (default: 50)")
    parser.add_argument("--traj-seed", type=int, default=2027, help="Circuit seed for trajectory overlay")
    parser.add_argument("--out-dir", type=str, default="results/core4", help="Output directory")
    parser.add_argument(
        "--only",
        type=str,
        default="all",
        choices=["all", "pid", "ddqn", "ppo", "sac", "plot"],
        help="Run all methods, a single method (cached), or merge & plot cached outputs",
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    test_seeds = list(range(1000, 1000 + args.test_tracks))
    eval_steps = list(range(args.eval_interval, args.timesteps + 1, args.eval_interval))

    if args.only in ("pid", "ddqn", "ppo", "sac"):
        for key, label, action_mode, is_on_policy in METHOD_ORDER:
            if key == args.only:
                data = run_method(key, label, action_mode, is_on_policy, args, test_seeds)
                cache_path = os.path.join(args.out_dir, f"cache_{key}.json")
                with open(cache_path, "w") as f:
                    json.dump(data, f, indent=2)
                print(f"Saved cache to {cache_path}")
                return

    results: Dict[str, Dict[str, float]] = {}
    curves: Dict[str, List[List[float]]] = {}
    seed_breakdown: Dict[str, List[Dict[str, float]]] = {}
    trajectories: Dict[str, Dict[str, Any]] = {}
    total_elapsed = 0.0

    for key, label, action_mode, is_on_policy in METHOD_ORDER:
        cache_path = os.path.join(args.out_dir, f"cache_{key}.json")
        if args.only == "plot":
            if not os.path.exists(cache_path):
                raise FileNotFoundError(f"Missing cached result: {cache_path}")
            with open(cache_path) as f:
                data = json.load(f)
        else:
            data = run_method(key, label, action_mode, is_on_policy, args, test_seeds)
            with open(cache_path, "w") as f:
                json.dump(data, f, indent=2)

        total_elapsed += float(data.get("elapsed_seconds", 0.0))
        results[label] = data["result"]
        seed_breakdown[label] = data["seed_evals"]
        if data["curves"] is not None:
            curves[label] = data["curves"]
        trajectories[label] = data["trajectory"]

    payload = {
        "elapsed_seconds": round(total_elapsed, 2),
        "timesteps_per_seed": args.timesteps,
        "eval_interval": args.eval_interval,
        "eval_steps": eval_steps,
        "seeds": args.seeds,
        "num_unseen_test_tracks": args.test_tracks,
        "zero_shot_results": results,
        "per_seed_results": seed_breakdown,
        "learning_curves": curves,
        "trajectories_seed": args.traj_seed,
        "trajectories": trajectories,
    }

    metrics_path = os.path.join(args.out_dir, "core4_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(payload, f, indent=2)

    plot_learning_curves(
        eval_steps,
        curves,
        results["Classical PD/PID"]["mean_return"],
        os.path.join(args.out_dir, "core4_learning_curves.png"),
    )
    plot_comparison_bars(results, os.path.join(args.out_dir, "core4_comparison_bars.png"))
    plot_trajectories(trajectories, args.traj_seed, os.path.join(args.out_dir, "core4_trajectories.png"))

    print(f"\nDone! Combined runtime: {total_elapsed:.1f}s. Outputs saved to {args.out_dir}/")


if __name__ == "__main__":
    main()
