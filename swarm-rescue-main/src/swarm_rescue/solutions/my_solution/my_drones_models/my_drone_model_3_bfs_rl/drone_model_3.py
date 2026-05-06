"""
MODEL 3: RL + BFS Hybrid Drone
==============================
- Hybrid approach: BFS plans the route, RL controls the movement
- Uses MlpPolicy (no memory, doesn't need it - BFS does the planning)
- REQUIRES occupancy grid (builds map online with lidar data)
- BFS finds safe, efficient waypoints
- RL learns to follow BFS guidance

This is the HYBRID PRODUCTION MODEL: BFS strategic planning + RL tactical control.
"""

import os
import math
import numpy as np
from stable_baselines3 import PPO

from swarm_rescue.simulation.drone.drone_abstract import DroneAbstract
from swarm_rescue.simulation.drone.controller import CommandsDict
from swarm_rescue.simulation.utils.pose import Pose
from swarm_rescue.solutions.my_solution.my_utils.occupancy_grid import OccupancyGrid


class DroneModel3(DroneAbstract):
    """Model 3: Hybrid RL+BFS (BFS planning + RL control)."""
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.iteration = 0
        self.estimated_pose = Pose()
        
        # Online occupancy grid (BFS uses this to find waypoints)
        resolution = 10
        self.grid = OccupancyGrid(
            size_area_world=self.size_area,
            resolution=resolution
        )
        
        # BFS waypoint tracking
        self.current_waypoint = None
        self.previous_action = np.zeros(3, dtype=np.float32)
        
        # Load the trained Model 3 brain
        print("[Model 3] Loading AI Brain (RL+BFS Hybrid - MlpPolicy + Occupancy Grid)...")
        script_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(script_dir, "model_3_brain.zip")
        
        if os.path.exists(model_path):
            self.rl_model = PPO.load(model_path, device="cpu")
            print(f"[Model 3] ✓ Loaded from: {model_path}")
        else:
            print(f"[Model 3] ✗ Model not found at: {model_path}")
            print(f"[Model 3] ✗ Please run training first: python train_model_3_bfs_rl.py")
            raise FileNotFoundError(f"Model 3 brain not found at {model_path}")

    def define_message_for_all(self) -> None:
        """Communication not needed for this model."""
        pass

    def control(self) -> CommandsDict:
        """
        Hybrid control: BFS plans safe routes, RL learns to follow them.
        This is the deployment model - uses occupancy grid with BFS.
        """
        
        # Read sensors
        lidar_dist = self.lidar_values()
        lidar_angles = self.lidar_rays_angles()
        
        # Estimate position
        gps_pos = self.measured_gps_position()
        compass_angle = self.measured_compass_angle()
        
        if gps_pos is not None and compass_angle is not None:
            self.estimated_pose = Pose(
                np.asarray(gps_pos),
                compass_angle
            )
            
            # Update occupancy grid with sensor data
            self.grid.update_grid(self.estimated_pose, lidar_dist, lidar_angles)

        # Visualization (every 10 iterations)
        if self.iteration % 10 == 0:
            self.grid.display_grid(self.estimated_pose)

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

        # 3. Target data from BFS (2 values)
        drone_pos = self.estimated_pose.position
        drone_angle = self.estimated_pose.orientation
        
        # Get current speed for BFS lookahead
        if v is not None:
            current_speed = math.sqrt(v[0]**2 + v[1]**2)
        else:
            current_speed = 0.0
        
        # ==========================================
        # BFS: Find next safe waypoint
        # ==========================================
        # Recalculate BFS path every 5 frames for smooth carrot movement
        if self.current_waypoint is None or self.iteration % 5 == 0:
            self.current_waypoint = self.grid.get_target_coordinate(drone_pos, current_speed)
        
        target_coords = self.current_waypoint if self.current_waypoint is not None else drone_pos
        
        dx = target_coords[0] - drone_pos[0]
        dy = target_coords[1] - drone_pos[1]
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
        # Get action from RL model (follows BFS waypoint)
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
