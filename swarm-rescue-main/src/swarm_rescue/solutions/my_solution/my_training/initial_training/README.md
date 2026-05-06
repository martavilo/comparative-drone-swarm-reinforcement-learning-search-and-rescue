# Initial Training

This folder contains the first RL prototype built at the start of the project. It is kept as a reference for the iterative development process.

## Files

| File | Purpose |
|------|---------|
| `drone_rl_env.py` | First training environment (single drone, basic reward) |
| `train_ppo.py` | Initial PPO training script |
| `training_runs/` | Logs and checkpoints from the early runs |

The drone class used during training (`MyTrainingDrone`) has been moved to `../training_utils/my_training_drone.py`, where it is shared by all later training environments.

## Context

This initial experiment established the observation space (181 lidar + 3 velocities + 2 target + 3 previous action = 189 dims) and the basic reward structure that all three comparison models later inherited. The trained brain from this phase is stored in `my_solution/my_drones_models/my_initial_drone/my_drone_brain.zip`.
