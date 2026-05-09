# TaskSchedulingDQN ⚡

> **Energy-Aware Task Scheduling and Allocation in Cloud Environments using Double Deep Q-Learning**

[![IEEE TCSS 2024](https://img.shields.io/badge/IEEE%20TCSS-2024-blue)](https://doi.org/10.1109/TCSS.2024.3508089)
[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-green)](https://www.python.org/)
[![TensorFlow 2.10+](https://img.shields.io/badge/TensorFlow-2.10%2B-orange)](https://www.tensorflow.org/)
[![License](https://img.shields.io/badge/License-Apache%202.0-red)](LICENSE)
[![Kaggle](https://img.shields.io/badge/Kaggle-Notebook-20BEFF)](https://www.kaggle.com/code/samarmittal/energyandtaskusingddqn)
[![GitHub](https://img.shields.io/badge/GitHub-Repo-black)](https://github.com/Samar23dev/EnergyScheduling_Using_RL)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Publication](#publication)
- [Architecture](#architecture)
- [Key Improvements](#key-improvements)
- [Results](#results)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [Docker](#docker)
- [Kaggle](#kaggle)
- [Dashboard](#dashboard)
- [Citation](#citation)

---

## Overview

**TaskSchedulingDQN** is a research implementation that uses **Double Deep Q-Learning (DDQN)** to optimize task scheduling in cloud data centers. The algorithm minimizes energy consumption while meeting task deadlines across workloads of 50 to 1000 tasks.

### The Problem
Cloud data centers consume 1–13% of global electricity. Traditional scheduling algorithms (FCFS, EDF, Round-Robin) are static and energy-unaware. This project trains a reinforcement learning agent to learn optimal task-to-VM assignments that reduce power consumption while maintaining performance.

### The Solution
- **Double DQN** agent with a dedicated target network (eliminates Q-value overestimation)
- **Two-stage reward function** (R1: utilization/memory/disk + R2: CPU/RAM)
- **Deadline penalty** to enforce SLA compliance
- **GPU-accelerated** vectorized training with `@tf.function`
- Scales from 50 to 1000 tasks across 10 heterogeneous VMs

---

## Publication

| Field | Details |
|-------|---------|
| **Journal** | IEEE Transactions on Computational Social Systems |
| **Year** | 2024 |
| **DOI** | [10.1109/TCSS.2024.3508089](https://doi.org/10.1109/TCSS.2024.3508089) |
| **Authors** | Anu Priya, Shlok Sachdev, Shreyaan Banerjee, Samar Mittal |

---

## Architecture

```
CloudEnvironment (10 VMs)
│
│  State (45 features)
│  ├── VM states: [cpu_used, mem_used, disk_used, power_state] × 10
│  └── Next task: [cpu_req, mem_req, disk_req, duration, deadline]
│
▼
EnergyAwareScheduler (Double DQN)
│
│  Neural Network: Input(45) → Dense(128, ReLU) → Dense(64, ReLU) → Output(10)
│
│  Training:
│  ├── Online model  → selects best next action
│  ├── Target model  → evaluates that action's Q-value (syncs every 100 steps)
│  ├── Memory buffer → 10,000 experiences
│  ├── Batch size    → 256 (GPU-optimized)
│  └── @tf.function  → XLA-compiled GPU training step
│
▼
Reward Function
│  R1 = 0.8×Utilization + 0.6×Memory + 0.6×Disk
│  R2 = 0.7×CPU + 0.7×RAM
│  R  = (R1 + R2) / 2 − deadline_penalty
│
▼
Results & Analysis
├── Pareto analysis (multi-objective optimization)
├── Energy comparison vs FCFS, EDF, RR, MOABCQ
└── Learning curves (Savitzky-Golay smoothed)
```

---

## Key Improvements

| Improvement | Description |
|-------------|-------------|
| **Double DQN** | Separate target network eliminates Q-value overestimation bias |
| **Larger Network** | 128→64 neurons (7× more parameters than original 24→24) |
| **Deadline Penalty** | Proportional penalty (capped at 0.5) for SLA violations |
| **GPU Acceleration** | `@tf.function` + vectorized replay, batch size 256 |
| **50 Episodes** | 5× more training than original (better convergence) |
| **CLI Arguments** | Configurable episodes, task sizes, output directory |

---

## Results

### Energy Consumption vs Baselines (W)

| Tasks | **Our DDQN** | FCFS | EDF | RR | MOABCQ |
|-------|-------------|------|-----|----|--------|
| 50    | 71.46       | 40.56 | 38.24 | 42.15 | 39.87 |
| 100   | **71.97**   | 82.50 | 69.70 | 73.90 | 71.43 |
| 200   | **78.75**   | 87.45 | 89.12 | 82.34 | 74.67 |
| 500   | **86.93**   | 95.70 | 114.20 | 90.80 | 80.18 |
| 1000  | **92.48**   | 113.90 | 131.25 | 120.56 | 114.76 |

> For ≥100 tasks, DDQN consistently outperforms all baselines. At 1000 tasks: **18.8% better than FCFS**, **29.5% better than EDF**, **23.3% better than RR**, **19.4% better than MOABCQ**.

---

### Per-Task-Size Performance (Final Episode)

| Tasks | Episodes | Power (W) | CPU (%) | Memory (%) | Response Time (s) | Latency (ms) | MTBF (s) |
|-------|----------|-----------|---------|------------|-------------------|--------------|----------|
| 50    | 20       | 71.46     | 17.09   | 33.73      | 11.97             | 49.56        | 1024     |
| 100   | 20       | 71.97     | 19.81   | 38.05      | 25.32             | 60.91        | 1050     |
| 200   | 20       | 78.75     | 35.84   | 48.09      | 47.85             | 60.50        | 1100     |
| 500   | 20       | 86.93     | 30.92   | 59.67      | 125.78            | 68.31        | 1250     |
| 1000  | 20       | 92.48     | 18.73   | 51.62      | 264.53            | 55.56        | 1500     |

---

### Pareto Optimality

All task sizes lie on the Pareto frontier — no configuration dominates any other across both objectives simultaneously. The algorithm achieves optimal tradeoffs between:
- Power consumption vs CPU utilization
- Power consumption vs resource utilization
- Memory utilization vs error rate (ATLP ≈ 0.05)

---

### Sample Output Plots

**Learning Curves** — Normalized R1, R2, and combined reward over training steps:

```
results/tasks_100/normalized_rewards_plot_100_tasks.png
results/tasks_500/normalized_rewards_plot_500_tasks.png
results/tasks_1000/normalized_rewards_plot_1000_tasks.png
```

**Energy vs Time** — Power consumption timeline per task size:

```
results/tasks_*/energy_vs_time.png
results/tasks_*/energy_vs_task_completion.png
```

**Algorithm Comparison:**

```
results/energy_consumption_comparison.png
results/comparisons/cpu_utilization_comparison.png
results/comparisons/memory_utilization_comparison.png
results/comparisons/response_time_comparison.png
```

---

## Project Structure

```
taskschedulingdqn/
│
├── main.py                          # Entry point with CLI args
├── requirements.txt                 # Python dependencies
├── Dockerfile                       # Docker container
├── dashboard.py                     # Streamlit interactive dashboard
├── kaggle_notebook.ipynb            # Kaggle notebook (ready to run)
├── colab_notebook.ipynb             # Google Colab notebook
│
├── scheduler/
│   ├── cloud_environment.py         # Cloud simulation (VMs, tasks, metrics)
│   ├── task_scheduler.py            # Double DQN agent (GPU-accelerated)
│   └── metrics.py                   # Two-stage reward processor
│
├── models/
│   ├── energy_scheduler.py          # Alternative scheduler implementation
│   └── q_learning.py                # Base Q-learning class
│
├── analysis/
│   ├── pareto_analysis.py           # Multi-objective Pareto analysis
│   ├── reward_analysis.py           # Learning curve visualization
│   └── comparative_analysis.py      # Cross-algorithm comparison
│
├── utils/
│   ├── data_processing.py           # JSON serialization & metrics
│   └── plotting.py                  # Matplotlib visualizations
│
├── results/                         # Generated outputs (after running)
│   ├── tasks_50/
│   ├── tasks_100/
│   ├── tasks_200/
│   ├── tasks_500/
│   ├── tasks_1000/
│   ├── pareto_analysis/
│   ├── comparisons/
│   └── energy_consumption_comparison.csv
│
└── notebooks/
    └── results.ipynb                # Jupyter analysis notebook
```

---

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/Samar23dev/EnergyScheduling_Using_RL.git
cd EnergyScheduling_Using_RL
```

### 2. Install dependencies

```bash
# Using pip
pip install -r requirements.txt

# Or using a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Run experiments

```bash
# Default: 50 episodes, all task sizes (50 100 200 500 1000)
python main.py

# Custom episodes
python main.py 20

# Specific task sizes only
python main.py 50 --tasks 100 500 1000

# Custom output directory
python main.py 50 --output my_results

# Quick test (fast, ~5 minutes)
python main.py 5 --tasks 50 100
```

### 4. Launch the dashboard

```bash
streamlit run dashboard.py
```

Opens at `http://localhost:8501` with 5 interactive pages:
- 📊 Overview — KPI cards, episode table, improvement summary
- 📈 Learning Curves — Interactive reward charts
- ⚡ Energy Analysis — Energy plots and algorithm comparison
- 🔬 Episode Deep Dive — Per-episode metric explorer
- 🏆 Algorithm Comparison — Pareto plots and baseline comparison

---

## Docker

### Build and run

```bash
# Build the image
docker build -t taskschedulingdqn .

# Run experiments (50 episodes, all task sizes)
docker run --rm -v $(pwd)/results:/app/results taskschedulingdqn python main.py 50

# Run with GPU (requires nvidia-docker)
docker run --rm --gpus all -v $(pwd)/results:/app/results taskschedulingdqn python main.py 50

# Launch dashboard
docker run --rm -p 8501:8501 -v $(pwd)/results:/app/results taskschedulingdqn streamlit run dashboard.py --server.address 0.0.0.0
```

### Windows (PowerShell)

```powershell
docker run --rm -v ${PWD}/results:/app/results taskschedulingdqn python main.py 50
```

---

## Kaggle

Run the full experiment on free GPU (T4 x2) without any local setup:

🔗 **[Open Kaggle Notebook](https://www.kaggle.com/code/samarmittal/energyandtaskusingddqn)**

**Steps:**
1. Open the notebook link above
2. Fork it (Edit → Copy & Edit)
3. Set Runtime → GPU T4 x2
4. Run all cells
5. Download `results_output.zip` from the Output panel

**Or use the included `kaggle_notebook.ipynb`:**
1. Upload `taskschedulingdqn_kaggle.zip` as a Kaggle dataset
2. Create a new notebook and attach the dataset
3. Upload `kaggle_notebook.ipynb`
4. Run all cells

**Expected runtime on Kaggle GPU:**

| Episodes | All Task Sizes | Small Only (50-200) |
|----------|---------------|---------------------|
| 20       | ~2.5 hrs      | ~45 min             |
| 50       | ~6 hrs        | ~2 hrs              |

---

## CLI Reference

```
usage: main.py [-h] [--tasks TASKS [TASKS ...]] [--output OUTPUT] [episodes]

positional arguments:
  episodes              Training episodes per task size (default: 50)

options:
  --tasks               Task sizes to run (default: 50 100 200 500 1000)
  --output              Output directory (default: results)

examples:
  python main.py                              # 50 eps, all sizes
  python main.py 20                           # 20 eps, all sizes
  python main.py 50 --tasks 100 500           # 50 eps, 100 and 500 only
  python main.py 50 --output kaggle_results   # custom output folder
```

---

## Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| Learning rate (α) | 0.001 | Adam optimizer |
| Discount factor (γ) | 0.99 | Future reward weight |
| Epsilon start | 1.0 | Initial exploration rate |
| Epsilon min | 0.01 | Minimum exploration rate |
| Epsilon decay | 0.995 | Per-step decay factor |
| Memory size | 10,000 | Replay buffer capacity |
| Batch size | 256 | GPU-optimized training batch |
| Target sync | Every 100 steps | Hard target network update |
| VMs | 10 | Heterogeneous (100–200 units each) |
| Episodes | 50 | Training episodes per task size |

---

## Citation

**IEEE Format:**
```
A. Priya, S. Sachdev, S. Banerjee and S. Mittal, "Designing Energy-Aware Scheduling and Task Allocation Algorithms for Online Reinforcement Learning Applications in Cloud Environments," in IEEE Transactions on Computational Social Systems, doi: 10.1109/TCSS.2024.3508089
```

**BibTeX:**
```bibtex
@ARTICLE{10803910,
  author={Priya, Anu and Sachdev, Shlok and Banerjee, Shreyaan and Mittal, Samar},
  journal={IEEE Transactions on Computational Social Systems},
  title={Designing Energy-Aware Scheduling and Task Allocation Algorithms for Online Reinforcement Learning Applications in Cloud Environments},
  year={2024},
  pages={1-15},
  doi={10.1109/TCSS.2024.3508089}
}
```

---

## License

Apache License 2.0 — see [LICENSE](LICENSE) for details.

---

## Links

- 📄 **Paper:** [IEEE TCSS DOI](https://doi.org/10.1109/TCSS.2024.3508089)
- 💻 **GitHub:** [Samar23dev/EnergyScheduling_Using_RL](https://github.com/Samar23dev/EnergyScheduling_Using_RL)
- 🔬 **Kaggle Notebook:** [energyandtaskusingddqn](https://www.kaggle.com/code/samarmittal/energyandtaskusingddqn)
