"""
MODEL 1: Dumb RL Drone with BFS Guidance
========================================
- Simple drone that learns to follow NEARBY targets (1-3m)
- Uses MlpPolicy (no memory)
- **NOW WITH OCCUPANCY GRID**: BFS finds valid nearby targets!
- Fast, reliable movement to BFS-selected waypoints

This is the BASELINE: simple task with intelligent target selection.

In training: Environment provided random targets
In deployment: Occupancy grid + BFS selects valid targets avoiding obstacles
"""

import os
import math
import numpy as np
import pathlib
from stable_baselines3 import PPO

from swarm_rescue.simulation.drone.drone_abstract import DroneAbstract
from swarm_rescue.simulation.drone.controller import CommandsDict
from swarm_rescue.simulation.utils.pose import Pose
from swarm_rescue.solutions.my_solution.my_utils.occupancy_grid import OccupancyGrid


class DroneModel1(DroneAbstract):
    """Model 1: Simple waypoint following with BFS-guided target selection."""
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.iteration = 0
        self.estimated_pose = Pose()
        
        # ===== OCCUPANCY GRID FOR BFS TARGET SELECTION =====
        # This allows the drone to:
        # 1. Build a map of the environment as it explores
        # 2. Use BFS to find nearby unexplored areas (1-3m range)
        # 3. Select valid targets that don't go through walls
        print("[Model 1] Initializing Occupancy Grid for BFS guidance...")
        try:
            self.grid = OccupancyGrid(
                size_area_world=self.size_area,
                resolution=10  # 10 pixels per cell
            )
            print(f"  ✓ Grid initialized: {self.size_area}")
        except Exception as e:
            print(f"  ✗ Grid initialization failed: {e}")
            self.grid = None
        
        self.target_coords = np.array([0.0, 0.0])
        self.previous_action = np.zeros(3, dtype=np.float32)
        
        # Load the trained Model 1 brain
        print("[Model 1] Loading AI Brain (Dumb RL - MlpPolicy)...")
        script_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(script_dir, "model_1_brain.zip")
        
        if os.path.exists(model_path):
            self.rl_model = PPO.load(model_path, device="cpu")
            print(f"[Model 1] ✓ Loaded from: {model_path}")
        else:
            print(f"[Model 1] ✗ Model not found at: {model_path}")
            print(f"[Model 1] ✗ Please run training first: python train_model_1_dumb_rl.py")
            raise FileNotFoundError(f"Model 1 brain not found at {model_path}")

    def define_message_for_all(self) -> None:
        """Communication not needed for this simple model."""
        pass

    def control(self) -> CommandsDict:
        """Control logic for Model 1 with BFS target selection."""
        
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

        # ===== UPDATE OCCUPANCY GRID =====
        # Use lidar measurements to build map of obstacles
        # This allows BFS to find paths around obstacles
        drone_pos = self.estimated_pose.position
        drone_angle = self.estimated_pose.orientation
        
        velocity = self.measured_velocity()
        angular_velocity = self.measured_angular_velocity()
        
        if self.grid is not None and lidar_dist is not None:
            try:
                lidar_angles = np.linspace(-np.pi, np.pi, len(lidar_dist))
                self.grid.update_grid(
                    pose=self.estimated_pose,
                    lidar_dist=lidar_dist,
                    lidar_angles=lidar_angles
                )
                
                # ===== SELECT TARGET VIA BFS =====
                # BFS finds nearby unexplored areas within 1-3m range
                # Respects obstacles found during exploration
                speed = 0.0
                if velocity is not None:
                    speed = np.linalg.norm(velocity)
                
                self.target_coords = self.grid.get_target_coordinate(
                    drone_pos,
                    current_speed=speed
                )

                if self.iteration % 10 == 0:
                    self.grid.display_grid(self.estimated_pose)
            except Exception as e:
                print(f"[Model 1] BFS failed: {e}, keeping previous target")
        else:
            # Fallback: use static nearby target if grid not available
            if self.iteration % 50 == 0:
                angle = np.random.uniform(-math.pi, math.pi)
                dist = np.random.uniform(1.0, 3.0)
                self.target_coords = drone_pos + np.array([
                    math.cos(angle) * dist,
                    math.sin(angle) * dist
                ])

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
        if velocity is not None and angular_velocity is not None:
            velocities = np.array([velocity[0]/100.0, velocity[1]/100.0, angular_velocity/10.0], dtype=np.float32)
        else:
            velocities = np.zeros(3, dtype=np.float32)

        # 3. Target data (2 values)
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
        # Get action from RL model
        # ==========================================
        action, _states = self.rl_model.predict(obs, deterministic=True)

        command: CommandsDict = {
            "forward": float(action[0]),
            "lateral": float(action[1]),
            "rotation": float(action[2]),
            "grasper": 0
        }
        
        self.previous_action = np.array([float(action[0]), float(action[1]), float(action[2])], 
                                        dtype=np.float32)

        self.iteration += 1
        return command
