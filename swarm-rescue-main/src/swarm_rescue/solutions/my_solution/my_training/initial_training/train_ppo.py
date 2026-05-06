import os
import datetime
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.logger import configure 

from swarm_rescue.solutions.my_solution.my_training.initial_training.drone_rl_env import DroneRLEnv 

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # ==========================================
    # CREATE A UNIQUE FOLDER FOR THIS SPECIFIC RUN
    # ==========================================
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_name = f"run_{timestamp}"
    
    # The master directory for all runs
    run_dir = os.path.join(script_dir, "training_runs", run_name)
    os.makedirs(run_dir, exist_ok=True)
    
    print(f"All logs for this session will be saved to: {run_dir}")

    # 1. Initialize the environment
    print("Initializing environment...")
    env = DroneRLEnv()
    check_env(env)

    # 2. Setup Logging (Episode Monitor)
    # Save monitor.csv directly into this run's folder!
    env = Monitor(env, run_dir)

    # 3. Setup Master Logger (Terminal + CSV + TensorBoard)
    # This puts progress.csv AND the TensorBoard event files in this run's folder!
    new_logger = configure(run_dir, ["stdout", "csv", "tensorboard"])

    # 4. Setup the Checkpoint Callback
    # We can also save the models inside this run's folder so everything is kept together
    models_path = os.path.join(run_dir, "saved_models")
    os.makedirs(models_path, exist_ok=True)
    checkpoint_callback = CheckpointCallback(
        save_freq=50_000,
        save_path=models_path,
        name_prefix="drone_model" 
    )

    # 5. Initialize the PPO Model
    print("Initializing PPO model...")
    model = PPO(
        policy="MlpPolicy", 
        env=env, 
        verbose=1,
        learning_rate=0.0001,  # Your smart change (Slow & Steady)
        ent_coef=0.01,         # NEW: Forces the drone to keep exploring slightly
        device="cpu"
    )
    
    # Attach our custom logger
    model.set_logger(new_logger)

    # 6. Train the Model
    training_steps = 2_000_000
    print(f"Starting training for {training_steps} steps...")
    
    model.learn(total_timesteps=training_steps, callback=checkpoint_callback)

    # 7. Save the Final Model
    training_save_path = os.path.join(run_dir, "final_drone_brain")
    model.save(training_save_path)
    save_path = os.path.join(script_dir, "my_drone_brain")
    model.save(save_path)
    print(f"Training complete! Final model saved to {save_path}.zip")

if __name__ == '__main__':
    main()