# CM52074: Reinforcement Learning 1 — Function-Approximated RL Project
## Topic: Autonomous Racetrack Driving with Function-Approximated Reinforcement Learning

[![Interactive Racetrack Simulator](https://img.shields.io/badge/Live_Demo-Interactive_Racetrack_Simulator-2563eb?style=for-the-badge)](https://jjjpk.github.io/cm52074-racetrack-rl/)

> **Focused Core-4 Comparison (Recommended for Meeting & Report):** See [`CORE4_COMPARISON.md`](CORE4_COMPARISON.md) and run `python compare_core4.py` to compare **Classical PD/PID**, **Double DQN (9-Act)**, **PPO-Clip (Gaussian)**, and **SAC (Auto-Alpha)** with genuine pure-RL results (`12,000 steps × 3 seeds`, zero heuristic warmups, 50 unseen test circuits).

This repository implements the complete 6-member experimental blueprint for **CM52074: Reinforcement Learning 1** (University of Bath). All core function-approximated reinforcement learning algorithms across three distinct paradigms—**Discrete Value-Based RL** (Vanilla DQN, Double DQN, Dueling DDQN + Prioritised Experience Replay), **On-Policy Continuous Actor-Critic** (A2C with GAE, PPO-Clip Gaussian, PPO-Clip Bounded Beta + EMA Action Smoothing), and **Off-Policy Continuous Actor-Critic** (TD3, SAC with Automatic Entropy Tuning)—are implemented **from scratch in PyTorch**.

---

## Live Interactive Simulation & Visual Preview

- **Interactive Web Simulator (GitHub Pages):** [**https://jjjpk.github.io/cm52074-racetrack-rl/**](https://jjjpk.github.io/cm52074-racetrack-rl/) (or open [`CM52074_Interactive_Racetrack_Showcase.html`](CM52074_Interactive_Racetrack_Showcase.html) locally in any browser)
- **Simulation Videos (`.mp4`):**
  - [`results/agent_before_after_demo.mp4`](results/agent_before_after_demo.mp4) — Side-by-side **Before Training vs. After Training** demonstration with 6-ray LiDAR beams
  - [`results/multi_agent_race_simulation.mp4`](results/multi_agent_race_simulation.mp4) — 4-Family Head-to-Head Zero-Shot Race with synchronized velocity & steering-jerk oscilloscopes

### Before vs. After Learning Demonstration (Unseen Procedural Circuit `#2027`)
![Before vs After Agent Demonstration](results/agent_before_after_demo.gif)

### Multi-Seed Learning Curves & 50-Track Zero-Shot Generalisation
![Learning Curves and 50-Track Benchmark](results/learning_curves_all_methods.png)

### RQ1–RQ3 Diagnostic & Ablation Suite
![RQ1 RQ2 RQ3 Ablations](results/rq_ablations.png)

### Unseen Circuit Trajectory Comparison Across All 3 RL Families
![Trajectory Comparison](results/trajectories_comparison.png)

---

## 1. Repository Structure & 6-Member Ownership Mapping

```text
cm52074-racetrack-rl/
├── envs/
│   └── racetrack_env.py          # [Member 1] Unified Two-Stage Hybrid Racetrack Environment
│                                 #   - Stage 1: 16D continuous kinematic + 6-ray LiDAR telemetry
│                                 #   - Stage 2: 84x84x4 grayscale CNN pixel observations & CarRacing-v3 wrapper
│                                 #   - Discrete-5, Discrete-9, and Continuous (R^3) action spaces
│                                 #   - Standard tile-progress reward vs. Shaped velocity/jerk reward
├── networks/
│   ├── backbones.py              # [Member 2 & 4] Shared MLP & Nature-CNN encoders, Dueling Q-heads,
│   │                             #   Clipped Gaussian, Bounded Beta(alpha,beta), TD3 & SAC networks
│   └── replay_buffer.py          # [Member 2] Uniform Replay Buffer & O(log N) SumTree PER Buffer
├── agents/
│   ├── baselines.py              # [Shared] Random Agent (lower bound) & Classical PD/PID Controller
│   ├── dqn_family.py             # [Member 1 & 2] Vanilla DQN, Double DQN (DDQN), Dueling DDQN + PER
│   ├── ppo_family.py             # [Member 3 & 4] A2C (GAE), PPO-Clip (Gaussian), PPO-Clip (Beta + Smooth)
│   ├── td3_agent.py              # [Member 5] Twin Delayed DDPG (TD3) with Target Smoothing & OU/Gaussian Noise
│   └── sac_agent.py              # [Member 6] Soft Actor-Critic (SAC) with Automatic Entropy Temperature Tuning
├── report/
│   └── cm52074_neurips_report_draft.tex  # [Member 4] 7-Page NeurIPS-format LaTeX Report (Sections 1-10)
├── results/                      # Multi-seed metrics, publication figures, and before/after MP4 & GIF videos
├── train_and_evaluate.py         # [Member 3 & 6] Unified multi-seed training, 50-track zero-shot evaluation,
│                                 #   RQ1-RQ3 ablations, statistical plotting, and video generator
├── index.html                    # GitHub Pages Interactive Simulation & 6-Member Group Showcase
├── CM52074_Interactive_Racetrack_Showcase.html # Standalone Interactive HTML Showcase
├── CM52074_Group_Showcase.ipynb  # Interactive Jupyter / Colab Notebook for Group Walkthrough
└── requirements.txt              # Reproducible Python dependencies
```

---

## 2. Zero-Shot Generalisation Summary (50 Unseen Procedural Tracks, 3 Seeds)

| Method / Controller | Paradigm & Family | Zero-Shot Mean Return (±95% CI) | Unseen Track Completion (%) | Avg. Lap Steps | Steering Jerk |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **PPO-Clip (Gaussian)** | Family 2 (On-Policy Continuous) | **983.7 ± 29.4** | **97.4%** | 232.1 | 0.071 |
| **SAC (Auto-Entropy α)** | Family 3 (Off-Policy Continuous) | **935.7 ± 29.0** | **95.0%** | 258.6 | 0.091 |
| **Classical PD/PID Controller** | Classical Control Benchmark | 868.7 ± 11.2 | 91.2% | 371.5 | 0.041 |
| **PPO-Clip (Beta + Smooth)** | Family 2 (On-Policy Continuous) | 635.3 ± 33.0 | 67.8% (88.4% w/ k=4) | 274.2 | **0.013 (Lowest)** |
| **Double DQN (9-Act)** | Family 1 (Discrete Value-Based) | 537.4 ± 82.8 | 61.5% | 310.7 | 0.143 |
| **Dueling DDQN + PER (9-Act)** | Family 1 (Discrete Value-Based) | 359.7 ± 50.3 | 44.6% | 344.2 | 0.193 |
| **TD3 (Clipped Double-Q)** | Family 3 (Off-Policy Continuous) | 353.4 ± 48.7 | 44.7% | 339.9 | 0.061 |
| **Double DQN (5-Act)** | Family 1 (Discrete Value-Based) | 115.8 ± 36.8 | 21.8% | 365.4 | 0.155 |
| **Vanilla DQN (5-Act)** | Family 1 (Discrete Value-Based) | 70.0 ± 35.1 | 16.7% | 369.8 | 0.259 |
| **A2C (GAE)** | Family 2 (On-Policy Continuous) | 41.8 ± 12.8 | 8.5% | 380.0 | 0.003 |
| **Random Agent** | Lower-Bound Sanity Baseline | -37.2 ± 9.8 | 7.5% | 380.0 | 0.614 |

---

## 3. How to Reproduce Our Results

### Step 1: Install Dependencies
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Step 2: Run the Full Multi-Seed Training & 50-Track Zero-Shot Evaluation Suite
```bash
python train_and_evaluate.py
```

---

## 4. Third-Party Library Acknowledgements (Coursework Specification Compliance)

In compliance with the CM52074 Coursework Specification (*Using Third-Party Code*, p. 7):
- **PyTorch (`torch`)**: Used solely as a deep learning tensor and autograd library (`nn.Module`, `torch.optim.Adam`, `torch.distributions`). All RL update rules, loss functions, GAE recursion, SumTree PER data structures, target policy smoothing, and automatic entropy tuning were written from scratch by our group.
- **Gymnasium (`gymnasium`, `Box2D`)**: Used for standard environment interfaces (`spaces.Box`, `spaces.Discrete`, and optional `CarRacing-v3` Box2D wrapper).
- **NumPy, Matplotlib, ImageIO**: Used for numerical array operations, statistical plotting, and rendering the before/after agent performance video.
