"""
MODEL 2: Memory RL Drone (LSTM)
===============================
- Drone with LSTM memory learns to EXPLORE far targets (15-25m)
- Uses MlpLstmPolicy (requires stateful prediction)
- Does NOT need occupancy grid (learns implicit path planning via memory)
- Learns implicit maze solving through trajectory history

This is the PURE EXPLORATION model: learns memory of environment.
"""

import os
import math
import numpy as np
from sb3_contrib import RecurrentPPO

from swarm_rescue.simulation.drone.drone_abstract import DroneAbstract
from swarm_rescue.simulation.drone.controller import CommandsDict
from swarm_rescue.simulation.utils.pose import Pose
from swarm_rescue.solutions.my_solution.my_utils.occupancy_grid import OccupancyGrid


class DroneModel2(DroneAbstract):
    """Model 2: LSTM-based exploration (learns implicit path planning)."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.iteration = 0
        self.estimated_pose = Pose()

        # LSTM state tracking (for RecurrentPPO)
        self.lstm_states = None
        self.episode_starts = np.array([True])

        # Target tracking (learns to reach FAR targets)
        self.target_coords = np.array([0.0, 0.0])
        self.previous_action = np.zeros(3, dtype=np.float32)

        # Occupancy grid for visualisation only (no BFS — LSTM handles navigation)
        print("[Model 2] Initializing Occupancy Grid for visualisation...")
        try:
            self.grid = OccupancyGrid(
                size_area_world=self.size_area,
                resolution=10
            )
            print(f"  ✓ Grid initialized: {self.size_area}")
        except Exception as e:
            print(f"  ✗ Grid initialization failed: {e}")
            self.grid = None
        
        # Load the trained Model 2 brain
        print("[Model 2] Loading AI Brain (Memory RL - MlpLstmPolicy)...")
        script_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(script_dir, "model_2_brain.zip")
        
        if os.path.exists(model_path):
            self.rl_model = RecurrentPPO.load(model_path, device="cpu")
            print(f"[Model 2] ✓ Loaded from: {model_path}")
        else:
            print(f"[Model 2] ✗ Model not found at: {model_path}")
            print(f"[Model 2] ✗ Please run training first: python train_model_2_memory_rl.py")
            raise FileNotFoundError(f"Model 2 brain not found at {model_path}")

    def define_message_for_all(self) -> None:
        """Communication not needed for this model."""
        pass

    def control(self) -> CommandsDict:
        """
        LSTM-based control: learns to reach far targets (15-25m).
        Memory allows implicit path planning through maze-like environments.
        """
        
        # Read sensors
        lidar_dist = self.lidar_values()
        
        # Estimate position
        gps_pos = self.measured_gps_position()
        compass_angle = self.measured_compass_angle()
        
        if gps_pos is not None and compass_angle is not None:
            self.estimated_pose = Pose(
                np.asarray(gps_pos),
                compass_angle
            )

        # ===== UPDATE & DISPLAY OCCUPANCY GRID (visualisation only) =====
        if self.grid is not None and lidar_dist is not None:
            try:
                lidar_angles = np.linspace(-np.pi, np.pi, len(lidar_dist))
                self.grid.update_grid(
                    pose=self.estimated_pose,
                    lidar_dist=lidar_dist,
                    lidar_angles=lidar_angles
                )
                if self.iteration % 10 == 0:
                    self.grid.display_grid(self.estimated_pose)
            except Exception as e:
                print(f"[Model 2] Grid update failed: {e}")

        # ==========================================
        # Build observation (same as training)
        # ==========================================

        # 1. Lidar data (181 values)
        if lidar_dist is None:
            lidar_data = np.zeros(181)
        else:
            lidar_data = np.nan_to_num(
                np.array(lidar_dist, dtype=np.float32),
                nan=0.0, posinf=10.0, neginf=0.0
            )

        # 2. Velocity data (3 values)
        v = self.measured_velocity()
        w = self.measured_angular_velocity()
        
        if v is not None and w is not None:
            velocities = np.array([v[0]/100.0, v[1]/100.0, w/10.0], dtype=np.float32)
        else:
            velocities = np.zeros(3, dtype=np.float32)

        # 3. Target data (2 values)
        drone_pos = self.estimated_pose.position
        drone_angle = self.estimated_pose.orientation
        
        # For Model 2: Spawn far targets (15-25m away) to force exploration
        if self.iteration % 100 == 0:  # Update target less frequently
            # Spawn far target (15-25m away) - forces exploration
            angle = np.random.uniform(-math.pi, math.pi)
            dist = np.random.uniform(15.0, 25.0)
            self.target_coords = drone_pos + np.array([
                math.cos(angle) * dist,
                math.sin(angle) * dist
            ])
        
        dx = self.target_coords[0] - drone_pos[0]
        dy = self.target_coords[1] - drone_pos[1]
        distance = math.sqrt(dx**2 + dy**2)
        
        absolute_angle = math.atan2(dy, dx)
        relative_angle = absolute_angle - drone_angle
        relative_angle = (relative_angle + math.pi) % (2 * math.pi) - math.pi
        
        target_data = np.array([distance, relative_angle], dtype=np.float32)

        # 4. Concatenate observation (181 + 3 + 2 + 3 = 189)
        obs = np.concatenate((lidar_data, velocities, target_data, self.previous_action))
        obs = np.nan_to_num(obs.astype(np.float32), nan=0.0, posinf=10.0, neginf=0.0)
        
        if obs.shape != (189,):
            obs = np.zeros(189, dtype=np.float32)

        # ==========================================
        # Get action from LSTM model (with state tracking)
        # ==========================================
        # RecurrentPPO requires LSTM state management
        action, self.lstm_states = self.rl_model.predict(
            obs,
            state=self.lstm_states,
            episode_start=self.episode_starts,
            deterministic=True
        )

        command: CommandsDict = {
            "forward": float(action[0]),
            "lateral": float(action[1]),
            "rotation": float(action[2]),
            "grasper": 0
        }
        
        self.previous_action = np.array([float(action[0]), float(action[1]), float(action[2])], 
                                        dtype=np.float32)
        self.episode_starts = np.array([False])  # Only first iteration is episode start

        self.iteration += 1
        return command
