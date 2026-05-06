"""
Train Model 1: Dumb RL
======================
- Standard PPO with MlpPolicy (no memory)
- Learns to follow random nearby targets (1-3m)
- 200k steps (should learn quickly)
- This is your current training approach

Usage:
    python train_model_1_dumb_rl.py
"""

import os
import datetime
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.logger import configure

from swarm_rescue.solutions.my_solution.my_training.single_drones.model_1_dumb_rl.drone_rl_dumb_env import DroneRLDumbEnv


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_name = f"model_1_dumb_rl_{timestamp}"
    run_dir = os.path.join(script_dir, "training_runs", run_name)
    os.makedirs(run_dir, exist_ok=True)
    
    print(f"\n{'='*70}")
    print(f"MODEL 1: DUMB RL - Standard MLP, Random Targets (1-3m)")
    print(f"{'='*70}")
    print(f"Policy: MlpPolicy (no memory)")
    print(f"Training Steps: 200,000")
    print(f"Target Distance: 1.0-3.0 meters (easy task)")
    print(f"Maps: All 10 training maps")
    print(f"Expected Time: ~30-60 minutes")
    print(f"Logs saved to: {run_dir}")
    print(f"{'='*70}\n")

    print("Initializing Dumb RL environment...")
    env = DroneRLDumbEnv()
    check_env(env)

    env = Monitor(env, run_dir)
    new_logger = configure(run_dir, ["stdout", "csv", "tensorboard"])

    models_path = os.path.join(run_dir, "saved_models")
    os.makedirs(models_path, exist_ok=True)
    checkpoint_callback = CheckpointCallback(
        save_freq=50_000,
        save_path=models_path,
        name_prefix="model_1_dumb" 
    )

    print("Initializing PPO model (MlpPolicy)...")
    model = PPO(
        policy="MlpPolicy", 
        env=env, 
        verbose=1,
        learning_rate=0.0001,
        ent_coef=0.01,
        device="cpu"
    )
    
    model.set_logger(new_logger)

    training_steps = 200_000
    print(f"Starting training for {training_steps} steps...\n")
    
    model.learn(total_timesteps=training_steps, callback=checkpoint_callback)

    # Save to training folder (for records)
    training_save_path = os.path.join(run_dir, "final_model_1_dumb_rl")
    model.save(training_save_path)
    
    # Save to drone folder (for deployment)
    # Path: comparison_models/model_1_dumb_rl/train_model_1_dumb_rl.py
    # Goes up: ../../.. to get to my_solution/
    drone_models_dir = os.path.join(script_dir, "..", "..", "..", "my_drones_models", "my_drone_model_1_dumb_rl")
    os.makedirs(drone_models_dir, exist_ok=True)
    drone_brain_path = os.path.join(drone_models_dir, "model_1_brain")
    model.save(drone_brain_path)
    
    print(f"\n{'='*70}")
    print(f"Training complete!")
    print(f"  - Training record: {training_save_path}.zip")
    print(f"  - Deployment brain: {drone_brain_path}.zip")
    print(f"Logs saved to: {run_dir}")
    print(f"{'='*70}\n")


if __name__ == '__main__':
    main()
