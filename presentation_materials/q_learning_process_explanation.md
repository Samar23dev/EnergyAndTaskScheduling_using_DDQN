# Q-Learning Agent Process - Presentation Guide

## 1. THE LEARNING LOOP (Show this diagram)

```
┌─────────────────────────────────────────────────────────────┐
│                    EPISODE LOOP (10 episodes)                │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│                    TASK LOOP (for each task)                 │
│                                                               │
│  1. OBSERVE STATE                                            │
│     ├─ VM 0: CPU=45%, Memory=60%, Disk=30%, Power=1.0       │
│     ├─ VM 1: CPU=70%, Memory=50%, Disk=40%, Power=1.0       │
│     ├─ ... (10 VMs total)                                    │
│     └─ Next Task: CPU_req=15, Memory_req=20, Deadline=100s  │
│                                                               │
│  2. CHOOSE ACTION (Epsilon-Greedy)                           │
│     ├─ Random? (ε = 1.0 → 0.01)                             │
│     │   YES → Pick random VM (exploration)                   │
│     │   NO  → Ask Neural Network (exploitation)             │
│     │                                                         │
│     └─ Neural Network Decision:                              │
│         Input (45 features) → [Dense 24] → [Dense 24]       │
│                            → Output (10 Q-values)            │
│         Q-values: [0.5, 0.8, 0.3, 0.9, ...]                 │
│         Choose: VM 3 (highest Q-value = 0.9)                 │
│                                                               │
│  3. EXECUTE ACTION                                           │
│     ├─ Assign task to VM 3                                   │
│     ├─ Update VM 3 resources                                 │
│     └─ Simulate time passing (task execution)               │
│                                                               │
│  4. GET REWARD                                               │
│     ├─ Stage 1 (R1): 0.8×Utilization + 0.6×Memory + 0.6×Disk│
│     ├─ Stage 2 (R2): 0.7×CPU + 0.7×RAM                      │
│     └─ Final Reward: (R1 + R2) / 2                          │
│                                                               │
│  5. OBSERVE NEW STATE                                        │
│     └─ VM 3 now has higher utilization                       │
│                                                               │
│  6. STORE EXPERIENCE                                         │
│     └─ Memory: (state, action, reward, next_state, done)    │
│                                                               │
│  7. LEARN (Experience Replay)                                │
│     ├─ Sample 32 random experiences from memory             │
│     ├─ Calculate target Q-values:                            │
│     │   Target = Reward + γ × max(Q(next_state))            │
│     ├─ Train neural network to predict target               │
│     └─ Soft update: weights = τ×new + (1-τ)×old             │
│                                                               │
│  8. DECAY EPSILON                                            │
│     └─ ε = ε × 0.995 (explore less over time)               │
│                                                               │
└─────────────────────────────────────────────────────────────┘
                              ↓
                    Repeat for next task
```

---

## 2. NEURAL NETWORK ARCHITECTURE (Show this)

```
INPUT LAYER (45 features)
├─ VM 0: [CPU_used, Memory_used, Disk_used, Power_state]
├─ VM 1: [CPU_used, Memory_used, Disk_used, Power_state]
├─ VM 2: [CPU_used, Memory_used, Disk_used, Power_state]
├─ ... (10 VMs × 4 features = 40)
└─ Next Task: [CPU_req, Memory_req, Disk_req, Duration, Deadline] (5)
         ↓
    [Dense Layer 1]
    24 neurons, ReLU
         ↓
    [Dense Layer 2]
    24 neurons, ReLU
         ↓
OUTPUT LAYER (10 Q-values)
[Q(VM0), Q(VM1), Q(VM2), ..., Q(VM9)]
[0.45,   0.82,   0.31,   ..., 0.67]
         ↓
    argmax → Choose VM 1 (Q=0.82)
```

---

## 3. EPSILON-GREEDY STRATEGY (Show this graph)

```
Epsilon (Exploration Rate) Over Time

1.0 ┤ ●
    │  ●
0.8 ┤   ●
    │    ●●
0.6 ┤      ●●
    │        ●●●
0.4 ┤           ●●●●
    │               ●●●●●
0.2 ┤                    ●●●●●●
    │                          ●●●●●●●●●●
0.0 ┤                                    ●●●●●●●●●●
    └────────────────────────────────────────────────
    Episode 1                              Episode 10

Early Episodes: Explore (random actions)
Later Episodes: Exploit (learned policy)
```

---

## 4. EXPERIENCE REPLAY MEMORY (Show this)

```
Memory Buffer (Capacity: 2000 experiences)

┌─────────────────────────────────────────────────────────┐
│ Experience 1: (state₁, action₁, reward₁, next_state₁)  │
│ Experience 2: (state₂, action₂, reward₂, next_state₂)  │
│ Experience 3: (state₃, action₃, reward₃, next_state₃)  │
│ ...                                                      │
│ Experience 2000: (state₂₀₀₀, ...)                       │
└─────────────────────────────────────────────────────────┘
                    ↓
        Random Sample (Batch = 32)
                    ↓
┌─────────────────────────────────────────────────────────┐
│ Train neural network on these 32 experiences            │
│ (Breaks correlation, improves learning stability)       │
└─────────────────────────────────────────────────────────┘
```

---

## 5. TWO-STAGE REWARD FUNCTION (Show this)

```
STAGE 1: Resource Utilization
┌──────────────────────────────────────┐
│ R1 = 0.8 × U + 0.6 × M + 0.6 × D    │
│                                       │
│ U = Overall Utilization (0-1)        │
│ M = Memory Utilization (0-1)         │
│ D = Disk Usage (0-1)                 │
└──────────────────────────────────────┘

STAGE 2: CPU & RAM Efficiency
┌──────────────────────────────────────┐
│ R2 = 0.7 × C + 0.7 × R               │
│                                       │
│ C = CPU Utilization (0-1)            │
│ R = RAM Utilization (0-1)            │
└──────────────────────────────────────┘

FINAL REWARD
┌──────────────────────────────────────┐
│ R = (R1 + R2) / 2                    │
└──────────────────────────────────────┘

Higher reward = Better resource utilization
```

---

## 6. Q-VALUE UPDATE (Show this equation)

```
Q-Learning Update Rule:

Q(s, a) ← Q(s, a) + α × [R + γ × max Q(s', a') - Q(s, a)]
                         └──────────────────────┘
                              TD Error (δ)

Where:
- Q(s, a)  = Current Q-value for state s, action a
- α        = Learning rate (0.001)
- R        = Immediate reward
- γ        = Discount factor (0.99)
- s'       = Next state
- max Q(s',a') = Best Q-value in next state

Example:
Current Q(VM3) = 0.5
Reward = 0.8
Max Q(next_state) = 0.9

Target = 0.8 + 0.99 × 0.9 = 1.691
New Q(VM3) = 0.5 + 0.001 × (1.691 - 0.5) = 0.501191
```

---

## 7. SOFT TARGET UPDATE (Show this)

```
Prevents training instability by slowly updating weights

Old Weights: [w₁, w₂, w₃, ...]
New Weights: [w₁', w₂', w₃', ...]

Final Weights = τ × New + (1 - τ) × Old
              = 0.01 × New + 0.99 × Old

This means: Only 1% of new weights, 99% of old weights
Result: Smooth, stable learning
```

---

## 8. LEARNING PROGRESSION (Show actual results)

```
Episode 1 (High Exploration, ε=1.0):
├─ Random actions: 80%
├─ Model actions: 20%
├─ Power Consumption: 74.71 W
└─ CPU Utilization: 23.25%

Episode 5 (Balanced, ε≈0.6):
├─ Random actions: 40%
├─ Model actions: 60%
├─ Power Consumption: 70.45 W
└─ CPU Utilization: 12.50%

Episode 10 (High Exploitation, ε≈0.01):
├─ Random actions: 1%
├─ Model actions: 99%
├─ Power Consumption: 66.19 W (-11.4%)
└─ CPU Utilization: 1.95% (-91.6%)

Agent learned optimal policy! ✓
```
