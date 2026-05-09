# Data Generation Process - Presentation Guide

## 1. WORKLOAD GENERATION OVERVIEW

```
┌─────────────────────────────────────────────────────────────┐
│              CLOUD ENVIRONMENT INITIALIZATION                │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│                    CREATE 10 VIRTUAL MACHINES                │
│                                                               │
│  VM 0: CPU=150.5, Memory=180.2, Disk=220.8                  │
│  VM 1: CPU=120.3, Memory=195.7, Disk=175.4                  │
│  VM 2: CPU=165.8, Memory=170.1, Disk=200.3                  │
│  ...                                                          │
│  VM 9: CPU=145.2, Memory=188.9, Disk=190.7                  │
│                                                               │
│  Capacity Range: 100-200 units (random uniform)             │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│                    GENERATE TASK WORKLOAD                    │
│                                                               │
│  Task 0:                                                     │
│    ├─ CPU Required: 15.3 units                              │
│    ├─ Memory Required: 22.7 units                           │
│    ├─ Disk Required: 18.9 units                             │
│    ├─ Duration: 5.2 seconds                                 │
│    ├─ Arrival Time: 0.0 seconds                             │
│    └─ Deadline: 150.0 seconds                               │
│                                                               │
│  Task 1:                                                     │
│    ├─ CPU Required: 8.5 units                               │
│    ├─ Memory Required: 12.3 units                           │
│    ├─ Disk Required: 25.1 units                             │
│    ├─ Duration: 3.8 seconds                                 │
│    ├─ Arrival Time: 2.5 seconds                             │
│    └─ Deadline: 180.0 seconds                               │
│                                                               │
│  ... (Generate 50/100/200/500/1000 tasks)                   │
│                                                               │
│  Resource Range: 5-30 units (random uniform)                │
│  Duration Range: 1-10 seconds (random uniform)              │
│  Deadline Range: 100-200 seconds (random uniform)           │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. RANDOM GENERATION PARAMETERS

```python
# VM Generation (10 VMs)
for i in range(10):
    VirtualMachine(
        id = i,
        cpu_capacity = random.uniform(100.0, 200.0),
        memory_capacity = random.uniform(100.0, 200.0),
        disk_capacity = random.uniform(100.0, 200.0)
    )

# Task Generation (50-1000 tasks)
for i in range(num_tasks):
    Task(
        id = i,
        cpu_required = random.uniform(5.0, 30.0),
        memory_required = random.uniform(5.0, 30.0),
        disk_required = random.uniform(5.0, 30.0),
        duration = random.uniform(1.0, 10.0),
        arrival_time = i * random.uniform(0.5, 2.0),
        deadline = random.uniform(100.0, 200.0)
    )
```

---

## 3. EXAMPLE: GENERATED WORKLOAD (100 TASKS)

```
┌──────┬──────────┬────────────┬──────────┬──────────┬──────────┐
│ Task │ CPU Req  │ Memory Req │ Disk Req │ Duration │ Deadline │
├──────┼──────────┼────────────┼──────────┼──────────┼──────────┤
│  0   │  15.3    │   22.7     │   18.9   │   5.2s   │  150.0s  │
│  1   │   8.5    │   12.3     │   25.1   │   3.8s   │  180.0s  │
│  2   │  28.7    │   19.4     │   14.2   │   8.5s   │  120.0s  │
│  3   │  12.1    │   27.8     │   22.3   │   4.1s   │  165.0s  │
│  4   │  19.6    │   15.2     │   20.7   │   6.9s   │  140.0s  │
│ ...  │  ...     │   ...      │   ...    │   ...    │   ...    │
│  99  │  22.4    │   18.9     │   16.5   │   7.3s   │  175.0s  │
└──────┴──────────┴────────────┴──────────┴──────────┴──────────┘

Total Tasks: 100
Total CPU Required: 1,847.3 units
Total Memory Required: 1,923.6 units
Total Disk Required: 1,856.2 units
Average Duration: 5.5 seconds
```

---

## 4. STATE REPRESENTATION (45 FEATURES)

```
State Vector = [VM Features (40) + Next Task Features (5)]

VM Features (4 per VM × 10 VMs = 40):
┌────────────────────────────────────────────────────────┐
│ VM 0: [cpu_used/capacity, mem_used/capacity,          │
│        disk_used/capacity, power_state]               │
│       [0.45, 0.60, 0.30, 1.0]                         │
│                                                        │
│ VM 1: [0.70, 0.50, 0.40, 1.0]                        │
│ VM 2: [0.35, 0.65, 0.25, 1.0]                        │
│ ...                                                    │
│ VM 9: [0.55, 0.48, 0.52, 1.0]                        │
└────────────────────────────────────────────────────────┘

Next Task Features (5):
┌────────────────────────────────────────────────────────┐
│ [cpu_required/max_capacity,                           │
│  memory_required/max_capacity,                        │
│  disk_required/max_capacity,                          │
│  duration/max_duration,                               │
│  deadline/max_deadline]                               │
│                                                        │
│ [0.076, 0.113, 0.094, 0.52, 0.75]                    │
└────────────────────────────────────────────────────────┘

Final State Vector (45 features):
[0.45, 0.60, 0.30, 1.0, 0.70, 0.50, 0.40, 1.0, ..., 0.076, 0.113, 0.094, 0.52, 0.75]
```

---

## 5. METRICS CALCULATION (18 METRICS PER STEP)

```
After each task allocation, calculate:

RESOURCE METRICS:
├─ utilization: Average VM utilization (%)
├─ cpu_utilization: Average CPU usage (%)
├─ memory_utilization: Average memory usage (%)
├─ disk_usage: Average disk usage (%)
└─ ram_utilization: RAM-specific utilization (%)

PERFORMANCE METRICS:
├─ response_time: Time from arrival to completion (s)
├─ latency: Network/processing delay (ms)
├─ bandwidth: Data transfer rate (Mbps)
└─ load_average: System load (0-1)

ENERGY METRICS:
└─ power_consumption: Total power used (W)
    Formula: Σ(VM_utilization × base_power × efficiency)

RELIABILITY METRICS:
├─ mtbf: Mean Time Between Failures (hours)
├─ mttr: Mean Time To Repair (hours)
├─ error_rate: Percentage of failed tasks (%)
└─ rpm: Requests Per Minute

STORAGE METRICS:
└─ disk_io: Disk I/O operations per second
```

---

## 6. EXAMPLE: METRICS EVOLUTION

```
Time Step 0 (No tasks allocated):
┌─────────────────────────────────────────┐
│ utilization: 0.0%                       │
│ cpu_utilization: 0.0%                   │
│ memory_utilization: 0.0%                │
│ power_consumption: 0.0 W                │
│ response_time: 0.0 s                    │
└─────────────────────────────────────────┘

Time Step 50 (50 tasks allocated):
┌─────────────────────────────────────────┐
│ utilization: 45.2%                      │
│ cpu_utilization: 38.7%                  │
│ memory_utilization: 52.1%               │
│ power_consumption: 68.5 W               │
│ response_time: 0.145 s                  │
└─────────────────────────────────────────┘

Time Step 100 (All tasks allocated):
┌─────────────────────────────────────────┐
│ utilization: 52.8%                      │
│ cpu_utilization: 48.3%                  │
│ memory_utilization: 58.9%               │
│ power_consumption: 74.2 W               │
│ response_time: 0.167 s                  │
└─────────────────────────────────────────┘
```

---

## 7. DATA COLLECTION & STORAGE

```
During Training:
┌─────────────────────────────────────────────────────────┐
│ For each episode (10 episodes):                         │
│   For each task:                                        │
│     ├─ Store: (state, action, reward, next_state)      │
│     ├─ Store: Current metrics (18 values)              │
│     └─ Store: Energy consumption                       │
│                                                          │
│ After each episode:                                     │
│   ├─ Save episode summary                              │
│   ├─ Save reward history (R1, R2, time)                │
│   └─ Save final metrics                                │
└─────────────────────────────────────────────────────────┘

Output Files:
├─ experiment_details.json
│   └─ Contains all 10 episodes with metrics
│
├─ rewards_data_100_tasks.json
│   └─ Contains R1, R2, combined rewards over time
│
├─ comparative_metrics.json
│   └─ Contains normalized and ratio-based comparisons
│
└─ *.png files
    └─ Visualizations of all metrics
```

---

## 8. EXAMPLE: ACTUAL GENERATED DATA

```json
{
  "episode": 1,
  "final_metrics": {
    "utilization": 52.8,
    "cpu_utilization": 48.3,
    "memory_utilization": 58.9,
    "disk_usage": 45.7,
    "response_time": 0.167,
    "power_consumption": 74.71,
    "latency": 55.13,
    "bandwidth": 89.45,
    "mtbf": 1200.5,
    "mttr": 15.3,
    "error_rate": 0.02,
    "rpm": 450.2,
    "disk_io": 1250.8,
    "ram_utilization": 58.9,
    "load_average": 0.52
  },
  "avg_metrics": {
    "utilization": 48.2,
    "cpu_utilization": 42.1,
    "memory_utilization": 54.3,
    "power_consumption": 70.45,
    ...
  }
}
```

---

## 9. REWARD HISTORY DATA

```json
{
  "normalized": {
    "R1": [0.12, 0.15, 0.18, 0.22, ..., 0.85],
    "R2": [0.08, 0.11, 0.14, 0.19, ..., 0.78],
    "R": [0.10, 0.13, 0.16, 0.20, ..., 0.81],
    "time": [0.0, 5.2, 9.0, 12.8, ..., 550.0]
  },
  "original": {
    "R1": [0.45, 0.52, 0.58, 0.65, ..., 0.92],
    "R2": [0.38, 0.43, 0.49, 0.56, ..., 0.88],
    "R": [0.41, 0.47, 0.53, 0.60, ..., 0.90],
    "time": [0.0, 5.2, 9.0, 12.8, ..., 550.0]
  }
}
```

---

## 10. VISUALIZATION: DATA FLOW

```
Raw Data Generation
        ↓
┌───────────────────┐
│ VMs: 10           │
│ Tasks: 100        │
│ Episodes: 10      │
└───────────────────┘
        ↓
Training Process
        ↓
┌───────────────────┐
│ States: 1000      │
│ Actions: 1000     │
│ Rewards: 1000     │
│ Metrics: 18×1000  │
└───────────────────┘
        ↓
Data Processing
        ↓
┌───────────────────┐
│ JSON Files        │
│ PNG Plots         │
│ CSV Tables        │
└───────────────────┘
        ↓
Analysis & Results
```
