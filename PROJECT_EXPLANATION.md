# TaskSchedulingDQN - Complete Project Explanation

## 📚 Project Overview

**TaskSchedulingDQN** is a research implementation for **energy-aware task scheduling and allocation in cloud environments** using **Deep Q-Learning (Reinforcement Learning)**.

### Publication
- **Journal**: IEEE Transactions on Computational Social Systems
- **Year**: 2024
- **DOI**: 10.1109/TCSS.2024.3508089
- **Authors**: Harshal Janjani, Tanmay Agarwal, M. P. Gopinath, Vimoh Sharma, S. P. Raja

---

## 🎯 What Does This Project Do?

### The Problem
In cloud computing data centers, **task scheduling** is critical because:
1. **Energy consumption** is a major operational cost
2. **Tasks have different resource requirements** (CPU, memory, disk)
3. **Tasks have deadlines** that must be met
4. **VMs (Virtual Machines) have limited capacity**
5. Traditional heuristics (like First-Fit, Best-Fit) are inefficient

### The Solution
This project uses **Deep Q-Learning** to train an intelligent agent that:
- **Learns optimal task-to-VM assignments** over time
- **Minimizes energy consumption** while respecting task deadlines
- **Adapts to different workload patterns** (50 to 1000 tasks)
- **Outperforms traditional scheduling algorithms**

---

## 🧠 How It Works

### Key Concepts

#### 1. **Cloud Environment Simulation**
```
Virtual Machines (VMs)
├── VM-0: CPU=150, Memory=200, Disk=300
├── VM-1: CPU=120, Memory=180, Disk=250
└── VM-N: ...
```

**Task Queue**
```
Tasks to Schedule
├── Task-0: CPU_req=10, Memory_req=20, Deadline=100s
├── Task-1: CPU_req=15, Memory_req=25, Deadline=150s
└── Task-N: ...
```

#### 2. **Reinforcement Learning (Q-Learning)**

The agent learns through trial and error:

**State**: Current system state
- CPU usage on each VM
- Memory usage on each VM
- Disk usage on each VM
- Number of completed tasks
- Queue of pending tasks

**Action**: Which VM to assign the current task to
- Example: 10 VMs → 10 possible actions

**Reward**: Feedback signal
- **Positive reward**: Task completed within deadline with low energy
- **Negative reward**: Deadline violated or high energy consumption

**Goal**: Maximize cumulative reward over time

#### 3. **Neural Network (Deep Q-Learning)**

```
Input (State) → [Dense(24, ReLU)] → [Dense(24, ReLU)] → Output (Q-values)
                    ↓                    ↓                    ↓
              64 connections        64 connections        10 values
             (state features)       (hidden layer)        (actions)
```

The network learns to estimate which action is best for each state.

### Training Process

```
Episode Loop (iterations):
  ├── For each task in the episode:
  │   ├── Current state → Network → Get Q-values for each VM
  │   ├── Choose VM (exploration vs. exploitation)
  │   ├── Assign task to VM
  │   ├── Simulate time passing (execute tasks)
  │   ├── Calculate reward (energy consumed, deadline met?)
  │   ├── Store experience in memory
  │   └── Learn from batch of past experiences (replay)
  │
  └── Repeat for multiple episodes (10 episodes per task count)
```

---

## 🚀 What Happens When You Run `python main.py`

### Execution Flow

```
main.py
│
├─ Task 1: Run experiment with 50 tasks
│  ├── Create cloud environment with 10 VMs
│  ├── Generate 50 random tasks
│  ├── Train DQN agent for 10 episodes
│  ├── Episode 1: Random assignment → learn
│  ├── Episode 2-10: Improve scheduling
│  ├── Save results to results/tasks_50/
│  └── Clear session
│
├─ Task 2: Run experiment with 100 tasks
│  ├── (Repeat above with 100 tasks)
│  └── Save to results/tasks_100/
│
├─ Task 3: Run experiment with 200 tasks
├─ Task 4: Run experiment with 500 tasks
├─ Task 5: Run experiment with 1000 tasks
│
├─ Analysis 1: Pareto Analysis
│  └── Find trade-off solutions (energy vs. performance)
│
├─ Analysis 2: Comparative Analysis
│  └── Compare results across different task counts
│
└─ Analysis 3: Generate Visualizations
   └── Create plots showing learning curves
```

---

## 📊 What Gets Generated

### Output Structure

```
results/
├── tasks_50/
│   ├── comparative_metrics.json    ← Performance metrics
│   ├── experiment_details.json     ← Detailed info
│   └── rewards_data_50_tasks.json  ← Learning curve data
│
├── tasks_100/
│   ├── comparative_metrics.json
│   ├── experiment_details.json
│   └── rewards_data_100_tasks.json
│
├── tasks_200/ ... (same structure)
├── tasks_500/ ... (same structure)
├── tasks_1000/ ... (same structure)
│
├── pareto_analysis/
│   └── pareto_analysis_results.json ← Optimal trade-offs
│
├── analysis_results/
│   └── analysis_report.json         ← Summary report
│
├── energy_consumption_comparison.csv ← Energy comparison
│
└── (Plots and graphs)
    ├── rewards_smoothed_50.png
    ├── energy_comparison.png
    └── metrics_plots.png
```

### Key Metrics Collected

| Metric | What It Means |
|--------|---------------|
| **Total Energy Consumed** | Sum of energy used by all VMs |
| **Average Task Latency** | How long tasks take to complete |
| **Deadline Violations** | Tasks that missed their deadline |
| **VM Utilization** | How fully VMs are being used |
| **Learning Reward** | How well the agent is learning |
| **Cost** | Total operational cost (energy × price) |

---

## 📈 Timeline and Runtime

### Approximate Timeline
```
Start: python main.py
│
├─ Tasks 50-100: 15-20 minutes
├─ Tasks 200: 30-40 minutes
├─ Tasks 500: 45-60 minutes
├─ Tasks 1000: 60-90 minutes
│
├─ Pareto Analysis: 2-5 minutes
├─ Comparative Analysis: 5-10 minutes
│
└─ Done! (~2-4 hours total)
```

### What Happens in Each Episode

For **50 tasks** (takes ~2 minutes per episode):
1. Generate 50 random tasks with deadlines
2. Train agent through 10 episodes
3. Episode 1: Agent explores randomly (baseline performance)
4. Episode 2-5: Agent starts learning patterns
5. Episode 6-10: Agent performs optimally

---

## 🔬 Key Components Explained

### 1. **CloudEnvironment** (`scheduler/cloud_environment.py`)
- Simulates a data center with 10 VMs
- Each VM has CPU, memory, disk capacity
- Manages task execution and power consumption
- Calculates metrics (energy, latency, violations)

```python
env = CloudEnvironment()
env.generate_workload(num_tasks=100)  # Create 100 tasks
state = env.get_state()               # Get current system state
next_state, reward, done, metrics = env.step(action, model)  # Execute action
```

### 2. **EnergyAwareScheduler** (`models/energy_scheduler.py`)
- Deep Q-Network that learns scheduling decisions
- Neural network with 2 hidden layers
- Uses experience replay to improve learning
- Epsilon-greedy exploration strategy

```python
agent = EnergyAwareScheduler(state_size, action_size)
action = agent.act(state)                    # Choose VM
agent.remember(state, action, reward, next_state, done, delta_Q)  # Learn
agent.replay(batch_size=32)                  # Update network
```

### 3. **Analysis Tools** (`analysis/`)
- **Pareto Analysis**: Find optimal energy-performance trade-offs
- **Reward Analysis**: Plot learning curves
- **Comparative Analysis**: Compare across different workloads

### 4. **Visualization** (`utils/plotting.py`)
- Generate graphs showing:
  - Energy consumption over episodes
  - Reward improvement during training
  - Comparison across task counts
  - Pareto frontier of solutions

---

## 🧮 Hyperparameters

These control how the agent learns:

| Parameter | Value | Meaning |
|-----------|-------|---------|
| **Episodes** | 10 | Number of training iterations per task count |
| **Learning Rate** | 0.001 | How fast the network updates |
| **Gamma (Discount Factor)** | 0.99 | How much future rewards matter |
| **Epsilon (Exploration Rate)** | 1.0 → 0.01 | Gradually reduce randomness |
| **Batch Size** | 32 | How many experiences to learn from at once |
| **Memory Size** | 2000 | How many past experiences to remember |
| **Network Hidden Layers** | 24 neurons × 2 | Network architecture |

---

## 💡 Expected Results

### What You Should See

**Console Output Example:**
```
Starting experiment with 50 tasks...
Episode 1 completed: {'energy': 2500, 'latency': 45.2, 'violations': 3}
Episode 2 completed: {'energy': 2300, 'latency': 42.1, 'violations': 2}
Episode 3 completed: {'energy': 2150, 'latency': 40.5, 'violations': 1}
...
Episode 10 completed: {'energy': 1800, 'latency': 38.2, 'violations': 0}
✅ Completed experiment with 50 tasks

Pareto Optimal Solutions:
Task Size: 50, Energy: 1800, Latency: 38.2
Task Size: 100, Energy: 3100, Latency: 40.1
...
```

### Key Observations

1. **Energy consumption decreases** as the agent learns
2. **Deadline violations reduce** over episodes
3. **Larger task counts** require more energy but maintain similar efficiency
4. **Pareto analysis** shows trade-off between different metrics

---

## 🎓 Why Is This Important?

### Real-World Impact

1. **Cost Savings**: Data centers can save millions in energy costs
2. **Sustainability**: Reduced energy = reduced carbon footprint
3. **Performance**: Maintains service quality while reducing resources
4. **Scalability**: Works with different workload sizes
5. **Adaptability**: AI-based approach adapts to changing patterns

### Research Contribution

- Demonstrates **deep Q-learning effectiveness** for cloud scheduling
- Shows **multi-objective optimization** (energy vs. performance)
- Provides **baseline for future research**
- Practical implementation published in top-tier journal

---

## 📋 Project File Structure

```
TaskSchedulingDQN/
├── main.py                      ← Main entry point (RUN THIS)
├── requirements.txt             ← Dependencies
├── README.md                    ← Publication info
│
├── scheduler/
│   ├── cloud_environment.py     ← Cloud simulator
│   ├── task_scheduler.py        ← Scheduler logic
│   └── metrics.py               ← Metric calculations
│
├── models/
│   ├── energy_scheduler.py      ← DQN agent
│   └── q_learning.py            ← Q-learning algorithm
│
├── analysis/
│   ├── pareto_analysis.py       ← Multi-objective optimization
│   ├── reward_analysis.py       ← Learning curve analysis
│   └── comparative_analysis.py  ← Cross-experiment comparison
│
├── utils/
│   ├── data_processing.py       ← Result saving
│   └── plotting.py              ← Visualization
│
├── notebooks/
│   └── results.ipynb            ← Interactive analysis
│
└── results/                     ← Generated outputs
    ├── tasks_50/
    ├── tasks_100/
    ├── tasks_200/
    ├── tasks_500/
    ├── tasks_1000/
    ├── pareto_analysis/
    └── analysis_results/
```

---

## ✅ Summary

**What is it?** → An AI-based task scheduler for cloud computing
**How?** → Deep Q-Learning trains an agent to make optimal decisions
**Goal?** → Minimize energy consumption while meeting task deadlines
**Result?** → Outperforms traditional scheduling algorithms
**Runtime** → 2-4 hours to train on multiple workload sizes
**Output** → Metrics, visualizations, and analysis results

---

## 🚀 Ready to Run!

Execute this when ready:
```powershell
python main.py
```

Monitor progress and check `results/` folder for outputs once it completes! 📊
