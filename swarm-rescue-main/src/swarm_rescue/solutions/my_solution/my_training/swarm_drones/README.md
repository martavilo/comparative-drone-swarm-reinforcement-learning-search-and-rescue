# Swarm RL Training Framework

## Overview

This directory contains training environments and scripts for **multi-drone swarm exploration** using reinforcement learning. Three models are trained with different strategies:

| Model | Strategy | Policy | Target Distance | Coordination |
|-------|----------|--------|-----------------|---------------|
| **Model 1** | Independent + Collision Aware | MlpPolicy | 1-3m (nearby) | Distributed avoidance |
| **Model 2** | LSTM Learning Coordination | MlpLstmPolicy | 15-25m (exploration) | Implicit (via memory) |
| **Model 3** | BFS + Shared Grid + Cooperative | MlpPolicy | BFS-selected | Explicit (via BFS) |

## Mission

Each swarm of 3 drones must:
1. **Explore** the entire map together
2. **Minimize injury** (collisions with obstacles and mates)
3. **Maximize speed** (finish exploration quickly)

## Communication Protocol

Drones share information via `define_message_for_all()`:

```python
# Each drone broadcasts:
- Position (x, y)
- Target position (goal location)
- Grid data (discovered obstacles)

# Received from others:
- Other drones' positions (for collision avoidance)
- Other drones' targets (for cooperative target selection)
- Merged occupancy grid (unified map)
```

## Architecture

### `base_swarm_env.py`
Base environment class for all swarm models. Handles:
- Multi-drone simulation
- Synchronous stepping of all drones
- Swarm observation expansion (adding other drones' positions)
- Grid updates
- Reward calculation interface

**Key methods:**
- `reset()` → initializes swarm, returns dict of observations
- `step(actions)` → executes actions for all drones
- `_get_observations()` → expands single-drone obs to include swarm state
- `_calculate_rewards()` → subclass override for model-specific rewards

### `swarm_communication.py`
Communication infrastructure:
- `SwarmMessage` - standardized message format
- `SwarmCommunicationManager` - coordinates message exchange
- `extract_swarm_observation()` - builds observation including swarm context

### Model-Specific Environments

#### `drone_rl_swarm_dumb_env.py` (Model 1)
```
✓ Independent navigation to random nearby targets (1-3m)
✓ Collision penalties (-100 for hard collision)
✓ Fast training (~45-90 min)
✓ Baseline for swarm exploration
```

**Reward function:**
```
distance_reward     : +15.0 × Δdistance
collision_penalty   : -100.0 (hard), -10.0 × gradient (warning zone)
time_penalty        : -0.005
target_bonus        : +30.0
crash_penalty       : -50.0
```

#### `drone_rl_swarm_memory_env.py` (Model 2)
```
✓ LSTM learns implicit coordination
✓ Far targets (15-25m) force exploration together
✓ Learns to avoid duplicate targets via memory
✓ Slower training but learns cooperation (~6-10 hours)
```

**Reward function:**
```
distance_reward     : +8.0 × Δdistance (moderate)
collision_penalty   : -80.0 (hard), -5.0 × gradient
exploration_bonus   : +0.1 for active movement
target_bonus        : +100.0 (rare achievement!)
crash_penalty       : -40.0
```

#### `drone_rl_swarm_bfs_env.py` (Model 3)
```
✓ BFS pathfinding using individual + shared grids
✓ Cooperative target selection (avoid duplicates)
✓ Strong coordination via explicit planning
✓ Balanced training (~2-3 hours)
```

**Reward function:**
```
distance_reward     : +18.0 × Δdistance (strongest)
collision_penalty   : -150.0 (hard), -20.0 (warning)
turning_penalty     : -0.05 × |turn| (enforce BFS following)
target_bonus        : +50.0
coordination_bonus  : +0.5 per drone at good distance
crash_penalty       : -30.0
```

## Observation Space

**Single drone (189 dims):**
- 181: Lidar rays
- 3: Velocity (vx, vy, ω)
- 2: Target relative (distance, angle)
- 3: Previous action (forward, lateral, rotation)

**Swarm observation (expanded):**
- 189: Own data
- 4 × (N-1): Per other drone (rel_x, rel_y, target_rel_x, target_rel_y)
  - 3 drones → +8 dims = **197 dims total**
  - N drones → 189 + 4(N-1) dims

## Usage

### Train all three swarm models:

```bash
# From the swarm_drones/ directory:

# Train individual models:
cd model_1_swarm_dumb_rl && python train_model_1_swarm_dumb_rl.py
cd model_2_swarm_memory_rl && python train_model_2_swarm_memory_rl.py
cd model_3_swarm_bfs_rl && python train_model_3_swarm_bfs_rl.py

# Or train all sequentially (hands-off):
bash train_all_swarm_models.sh
```


### Monitor training:

```bash
# TensorBoard (run from the specific model folder)
tensorboard --logdir=model_X_swarm_yyy/training_runs

# Check progress
cat model_X_swarm_yyy/training_runs/*/progress.csv
```

## Output

Each training run creates:
```
training_runs/
└── model_X_swarm_yyy_2026-04-21_HH-MM-SS/
    ├── progress.csv              # Training metrics
    ├── monitor.csv               # Episode data
    ├── events.out.tfevents.*    # TensorBoard logs
    ├── final_model_X_swarm_*.zip # Trained brain
    └── saved_models/             # Checkpoints
```

Deployment brains are in:
```
my_solution/my_drones_models/
├── my_swarm_model_1_dumb_rl/swarm_model_1_brain.zip
├── my_swarm_model_2_memory_rl/swarm_model_2_brain.zip
└── my_swarm_model_3_bfs_rl/swarm_model_3_brain.zip
```
