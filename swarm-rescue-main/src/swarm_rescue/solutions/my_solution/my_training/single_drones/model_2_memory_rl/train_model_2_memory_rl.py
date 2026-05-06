"""
Train Model 2: Memory RL
========================
- RecurrentPPO with MlpLstmPolicy (with memory)
- Learns to explore AND navigate far targets (15-25m)
- 2M steps (needs long training for exploration)
- Tests if pure RL can solve the hard problem

Usage:
    python train_model_2_memory_rl.py
"""

import os
import datetime
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.logger import configure

from swarm_rescue.solutions.my_solution.my_training.single_drones.model_2_memory_rl.drone_rl_memory_env import DroneRLMemoryEnv


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_name = f"model_2_memory_rl_{timestamp}"
    run_dir = os.path.join(script_dir, "training_runs", run_name)
    os.makedirs(run_dir, exist_ok=True)
    
    print(f"\n{'='*70}")
    print(f"MODEL 2: MEMORY RL - LSTM Memory, Far Targets (15-25m)")
    print(f"{'='*70}")
    print(f"Policy: MlpLstmPolicy (with LSTM memory)")
    print(f"Training Steps: 2,000,000")
    print(f"Target Distance: 15.0-25.0 meters (HARD exploration task)")
    print(f"Maps: All 10 training maps")
    print(f"Expected Time: 4-8 hours")
    print(f"Logs saved to: {run_dir}")
    print(f"{'='*70}\n")

    print("Initializing Memory RL environment...")
    env = DroneRLMemoryEnv()
    check_env(env)

    env = Monitor(env, run_dir)
    new_logger = configure(run_dir, ["stdout", "csv", "tensorboard"])

    models_path = os.path.join(run_dir, "saved_models")
    os.makedirs(models_path, exist_ok=True)
    checkpoint_callback = CheckpointCallback(
        save_freq=100_000,
        save_path=models_path,
        name_prefix="model_2_memory" 
    )

    print("Initializing RecurrentPPO model (MlpLstmPolicy)...")
    model = RecurrentPPO(
        policy="MlpLstmPolicy", 
        env=env, 
        verbose=1,
        learning_rate=0.0001,
        ent_coef=0.01,
        device="cpu"
    )
    
    model.set_logger(new_logger)

    training_steps = 2_000_000
    print(f"Starting training for {training_steps} steps...\n")
    
    model.learn(total_timesteps=training_steps, callback=checkpoint_callback)

    # Save to training folder (for records)
    training_save_path = os.path.join(run_dir, "final_model_2_memory_rl")
    model.save(training_save_path)
    
    # Save to drone folder (for deployment)
    # Path: comparison_models/model_2_memory_rl/train_model_2_memory_rl.py
    # Goes up: ../../.. to get to my_solution/
    drone_models_dir = os.path.join(script_dir, "..", "..", "..", "my_drones_models", "my_drone_model_2_memory_rl")
    os.makedirs(drone_models_dir, exist_ok=True)
    drone_brain_path = os.path.join(drone_models_dir, "model_2_brain")
    model.save(drone_brain_path)
    
    print(f"\n{'='*70}")
    print(f"Training complete!")
    print(f"  - Training record: {training_save_path}.zip")
    print(f"  - Deployment brain: {drone_brain_path}.zip")
    print(f"Logs saved to: {run_dir}")
    print(f"{'='*70}\n")


if __name__ == '__main__':
    main()
