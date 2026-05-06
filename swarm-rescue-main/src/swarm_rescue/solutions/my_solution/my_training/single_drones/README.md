# 3-Model Comparison Framework

This directory contains three distinct RL approaches to train your drone for autonomous exploration and navigation.

## The 3 Models

### Model 1: Dumb RL
```
drone_rl_dumb_env.py → train_model_1_dumb_rl.py
```
- **Policy**: Standard MLP (no memory)
- **Task**: Follow random targets 1-3m away
- **Complexity**: Easy (simple waypoint following)
- **Training Steps**: 200,000 (~30-60 min)
- **Purpose**: Baseline for simple navigation

**Characteristics:**
- ✓ Fast to train
- ✓ Learns quickly to follow waypoints
- ✗ Cannot remember map layout
- ✗ Cannot plan ahead
- ✗ Not suitable for exploration

---

### Model 2: Memory RL  
```
drone_rl_memory_env.py → train_model_2_memory_rl.py
```
- **Policy**: LSTM-based (MlpLstmPolicy with RecurrentPPO)
- **Task**: Navigate to far targets 15-25m away
- **Complexity**: Hard (exploration + maze solving)
- **Training Steps**: 2,000,000 (~4-8 hours)
- **Purpose**: Pure RL with memory-based exploration

**Characteristics:**
- ✓ Has memory of past observations (via LSTM)
- ✓ Can learn implicit path planning
- ✓ Solves hard exploration task
- ✗ Needs very long training (2M steps)
- ✗ Slow convergence

---

### Model 3: RL + BFS
```
drone_rl_bfs_env.py → train_model_3_bfs_rl.py
```
- **Policy**: Standard MLP (no memory, BFS does planning)
- **Task**: Follow BFS-selected waypoints (online grid)
- **Complexity**: Medium (structured exploration)
- **Training Steps**: 500,000 (~1-2 hours)
- **Purpose**: Hybrid approach (what you deploy in my_drone.py)

**Characteristics:**
- ✓ Fast training (BFS guides exploration)
- ✓ Consistent behavior across maps
- ✓ Mirrors real deployment
- ✓ No memory overhead
- ✓ Clear separation: BFS plans, RL controls

---

## Directory Structure

```
single_drones/
├── README.md                            # This file
├── analyze_models.py                    # Analysis tool for all 3 models
├── analysis_results.log                 # Output from analyze_models.py
├── train_all_models.sh                  # Train all 3 sequentially
│
├── model_1_dumb_rl/
│   ├── drone_rl_dumb_env.py            # Environment
│   ├── train_model_1_dumb_rl.py        # Training script
│   ├── training.log                    # Output log from training run
│   └── training_runs/                  # Checkpoints and metrics
│
├── model_2_memory_rl/
│   ├── drone_rl_memory_env.py          # Environment
│   ├── train_model_2_memory_rl.py      # Training script
│   ├── training.log                    # Output log from training run
│   └── training_runs/                  # Checkpoints and metrics
│
└── model_3_bfs_rl/
    ├── drone_rl_bfs_env.py             # Environment
    ├── train_model_3_bfs_rl.py         # Training script
    ├── training.log                    # Output log from training run
    └── training_runs/                  # Checkpoints and metrics
```

Shared utilities used during training live in `../training_utils/`:
- `training_occupancy_grid.py` — grid class used by Model 3 and swarm environments
- `my_training_drone.py` — lightweight drone class used inside all training environments

---

## Quick Start

### Train Model 1
```bash
cd model_1_dumb_rl
python train_model_1_dumb_rl.py
```

### Train Model 2
```bash
cd model_2_memory_rl
python train_model_2_memory_rl.py
```

### Train Model 3
```bash
cd model_3_bfs_rl
python train_model_3_bfs_rl.py
```

### Train All (Sequential)
```bash
bash train_all_models.sh
```
This runs all three models one after the other (~6-10 hours) and saves each training log inside the respective model folder (`model_X/training.log`).

---

## Analysis & Comparison

### View Results While Training
```bash
# In separate terminal
tensorboard --logdir=model_X/training_runs
# Open http://localhost:6006
```

### Analyze All Completed Models
```bash
python analyze_models.py
# Generates comparison_report.json with metrics
```

### Analyze Specific Model
```bash
python analyze_models.py --model 1
python analyze_models.py --model 2
python analyze_models.py --model 3
```

---

## What to Compare

### Training Curves
| Metric | What It Means |
|--------|--------------|
| `rollout/ep_rew_mean` | Average episode reward (main metric) |
| `rollout/ep_len_mean` | Average episode length (should decrease as policy improves) |
| `train/policy_loss` | How well the policy is learning |

### Performance Metrics
- **Sample Efficiency**: Reward per million training steps
- **Convergence Speed**: How fast it reaches good performance
- **Final Performance**: Best reward achieved
- **Stability**: Variance in reward over episodes

---


## Output Files

Each model generates:
```
model_X/training_runs/model_X_YYYY-MM-DD_HH-MM-SS/
├── monitor.csv                      # Episode statistics
├── progress.csv                     # Training metrics
├── final_model_X.zip               # Trained model
├── saved_models/                   # Checkpoints
│   ├── model_X_50000.zip
│   ├── model_X_100000.zip
│   └── ...
└── events.out.tfevents.*           # TensorBoard logs
```

### Key File: progress.csv
```csv
serial_timesteps, total_timesteps, rollout/ep_rew_mean, rollout/ep_len_mean, ...
```

---

## Implementation Notes

### Observation Space (Shape: 189)
All three models use identical observations:
1. **Lidar** (181 values): Distance per degree
2. **Velocities** (3 values): vx, vy, ω (normalized)
3. **Target Info** (2 values): Distance to target, relative angle
4. **Previous Action** (3 values): Last forward, lateral, rotation

### Reward Structure (All Models)
All use the same reward function:
- Distance delta: +10.0 × improvement
- Time penalty: -0.01
- Anti-stall: -0.05 if forward < 0.1
- Turn penalty: -0.02 × |lateral|, -0.02 × |rotation|
- Proximity warning: -2.0 × danger_depth (when 0.25m < lidar < 0.4m)
- Crash penalty: -100.0
- Target reward: +50.0 × targets_reached

### What Differs

| Component | Model 1 | Model 2 | Model 3 |
|-----------|---------|---------|---------|
| Policy | MlpPolicy | MlpLstmPolicy | MlpPolicy |
| Algorithm | PPO | RecurrentPPO | PPO |
| Target Distance | 1-3m | 15-25m | BFS-selected |
| Training Steps | 200k | 2M | 500k |
| Environment | Random targets | Far random targets | Online BFS grid |

---