"""
MODEL 3: RL + BFS Environment
=============================
- Online occupancy grid building (like my_drone.py)
- BFS pathfinding to select target waypoints
- Standard MLP policy (no memory needed, BFS handles planning)
- Targets from BFS (explore unexplored areas)
- Mirrors real deployment in my_drone.py

This is the hybrid approach: BFS decides WHERE to go,
RL learns HOW to get there.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import math

from swarm_rescue.solutions.my_solution.my_training.my_training_maps.my_training_map_01 import MyTrainingMap01
from swarm_rescue.solutions.my_solution.my_training.my_training_maps.my_training_map_02 import MyTrainingMap02
from swarm_rescue.solutions.my_solution.my_training.my_training_maps.my_training_map_03 import MyTrainingMap03
from swarm_rescue.solutions.my_solution.my_training.my_training_maps.my_training_map_04 import MyTrainingMap04
from swarm_rescue.solutions.my_solution.my_training.my_training_maps.my_training_map_05 import MyTrainingMap05
from swarm_rescue.solutions.my_solution.my_training.my_training_maps.my_training_map_06 import MyTrainingMap06
from swarm_rescue.solutions.my_solution.my_training.my_training_maps.my_training_map_07 import MyTrainingMap07
from swarm_rescue.solutions.my_solution.my_training.my_training_maps.my_training_map_08 import MyTrainingMap08
from swarm_rescue.solutions.my_solution.my_training.my_training_maps.my_training_map_09 import MyTrainingMap09
from swarm_rescue.solutions.my_solution.my_training.my_training_maps.my_training_map_10 import MyTrainingMap10
from swarm_rescue.solutions.my_solution.my_training.training_utils.my_training_drone import MyTrainingDrone
from swarm_rescue.solutions.my_solution.my_training.training_utils.training_occupancy_grid import TrainingOccupancyGrid


class DroneRLBFSEnv(gym.Env):
    """
    RL + BFS: BFS plans, RL controls.
    Uses online occupancy grid to build map and find targets.
    """
    
    def __init__(self):
        super().__init__()
        
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(189,), dtype=np.float32)

        # Pre-load all maps
        print("Loading all training maps (RL+BFS)...")
        self.map_arsenal = {
            "01": MyTrainingMap01(drone_type=MyTrainingDrone),
            "02": MyTrainingMap02(drone_type=MyTrainingDrone),
            "03": MyTrainingMap03(drone_type=MyTrainingDrone),
            "04": MyTrainingMap04(drone_type=MyTrainingDrone),
            "05": MyTrainingMap05(drone_type=MyTrainingDrone),
            "06": MyTrainingMap06(drone_type=MyTrainingDrone),
            "07": MyTrainingMap07(drone_type=MyTrainingDrone),
            "08": MyTrainingMap08(drone_type=MyTrainingDrone),
            "09": MyTrainingMap09(drone_type=MyTrainingDrone),
            "10": MyTrainingMap10(drone_type=MyTrainingDrone)
        }

        self.the_map = None
        self.drone = None
        self.grid = None
        
        self.target_coords = np.array([0.0, 0.0])
        self.previous_distance_to_target = 0.0
        self.previous_health = 0
        self.previous_action = np.zeros(3, dtype=np.float32)
        self.current_step = 0
        self.targets_reached = 0
        self.bfs_steps_to_target = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Pick a random map
        map_choice = np.random.choice(list(self.map_arsenal.keys()))
        self.the_map = self.map_arsenal[map_choice]
        
        # Reset playground
        self.the_map._playground.reset() 
        self.drone = self.the_map._drones[0]
        
        # Initialize grid
        self.grid = TrainingOccupancyGrid(
            size_area_world=self.the_map._size_area,
            resolution=10
        )
        
        # Initialize GPS
        self.the_map._playground.step() 
        
        drone_pos = self.drone.measured_gps_position()
        if drone_pos is None: 
            drone_pos = np.array([0.0, 0.0])
        
        # Get initial BFS target
        self.target_coords = self.grid.get_target_coordinate(drone_pos)
        if self.target_coords is None:
            self.target_coords = drone_pos + np.array([1.0, 0.0])
        
        # Reset state
        self.previous_action = np.zeros(3, dtype=np.float32)
        self.previous_health = self.drone.drone_health
        self.current_step = 0
        self.targets_reached = 0
        self.bfs_steps_to_target = 0
        
        obs = self._get_observation()
        self.previous_distance_to_target = obs[-5]

        return obs, {}

    def step(self, action):
        # Get sensor data before moving
        lidar_dist = self.drone.lidar_values()
        lidar_angles = self.drone.lidar_rays_angles()
        
        # Execute action
        command = {
            "forward": float(action[0]),
            "lateral": float(action[1]),
            "rotation": float(action[2]),
            "grasper": 0  
        }
        self.drone.external_command = command 
        self.the_map._playground.step()
        
        # Update grid with new observations
        drone_pos = self.drone.measured_gps_position()
        if drone_pos is not None:
            # Get current pose (assuming compass gives orientation)
            from swarm_rescue.simulation.utils.pose import Pose
            drone_angle = self.drone.measured_compass_angle() or 0.0
            pose = Pose(position=drone_pos, orientation=drone_angle)
            self.grid.update_grid(pose, lidar_dist, lidar_angles)
        
        # Get new observation
        obs = self._get_observation()
        current_distance_to_target = obs[-5] 
        min_lidar_distance = float(np.min(obs[:181]))
        current_health = self.drone.drone_health

        reward = 0.0
        terminated = False
        truncated = False

        # ============================================================
        # MODEL 3 REWARD SHAPING: RL + BFS Hybrid Approach
        # ============================================================
        # This model learns to FOLLOW BFS-SELECTED WAYPOINTS.
        # BFS (Breadth-First Search) provides strategic planning.
        # RL provides tactical control (how to navigate to waypoints).
        #
        # Key insight: Trust the BFS planner!
        # BFS has calculated safe, efficient paths.
        # RL's job is to FOLLOW those paths, not deviate.
        #
        # Reward strongly for following BFS guidance.
        # Penalize deviation from the planned path.
        # Crashes should be rare (BFS avoids danger).
        # ============================================================

        # Reward 1: STRONG incentive to follow BFS waypoint
        # BFS has ALREADY SOLVED the "where" problem.
        # RL just needs to follow. Heavy reward = trust BFS.
        distance_delta = self.previous_distance_to_target - current_distance_to_target
        reward += float(distance_delta * 18.0)  # Strong: 18 (vs 15 for Model 1, 8 for Model 2)

        # Reward 2: MODERATE time penalty (waypoints are nearby)
        # BFS picks nearby waypoints, so shouldn't take long to reach.
        # But don't rush; give time for precise navigation.
        reward -= 0.008  # Moderate: 0.008 (vs 0.005)

        # Reward 3: ENFORCE forward progress to waypoints
        # Stalling wastes time on a planned path. Discourage it.
        if action[0] < 0.1:
            reward -= 0.04  # Moderate: 0.04 (vs 0.01 for Model 2)

        # Reward 4: PENALIZE deviation from BFS path
        # BFS chose a safe route. Excessive turning = ignoring BFS guidance.
        # The model should trust and follow the plan, not improvise.
        reward -= abs(action[1]) * 0.03  # Higher: 0.03 (vs 0.01 for Model 1)
        reward -= abs(action[2]) * 0.03  # Higher: 0.03 (vs 0.01 for Model 1)

        # Reward 5: MINIMAL proximity warning (BFS provides safety margin)
        # BFS avoids dangerous areas, so proximity warnings should be rare.
        # If they happen, it's RL deviating from the safe path.
        if 0.25 < min_lidar_distance < 0.4:
            danger_depth = 0.4 - min_lidar_distance
            proximity_penalty = danger_depth * 1.0  # Light: 1.0 (vs 1.5 for Model 2, 2.0 for Model 1)
            reward -= float(proximity_penalty)

        # Reward 6: LIGHT crash penalty (BFS provides safety!)
        # If RL follows BFS, crashes should be rare.
        # Light penalty encourages cautious control, not recklessness.
        if current_health < self.previous_health or min_lidar_distance <= 0.25:
            reward -= 50.0   # Light: 50 (vs 100 for Model 1)
            terminated = True

        # Reward 7: SOLID bonus for reaching BFS waypoints
        # Each waypoint reached = BFS plan executing correctly.
        # Good reward = RL is doing its job (following the plan).
        if current_distance_to_target < 0.5 and not terminated:
            self.targets_reached += 1
            # Good bonus: waypoint reached = RL control working.
            # Escalates: more waypoints = more progress through map.
            reward += float(60.0 * self.targets_reached)  # Moderate: 60 (between Model 1 and Model 2)

            # Get new BFS target
            if drone_pos is not None:
                new_target = self.grid.get_target_coordinate(drone_pos)
                if new_target is not None:
                    self.target_coords = new_target
                else:
                    # Fallback to random
                    angle = np.random.uniform(-math.pi, math.pi)
                    dist = np.random.uniform(2.0, 5.0)
                    self.target_coords = drone_pos + np.array([math.cos(angle)*dist, math.sin(angle)*dist])
            
            dx = self.target_coords[0] - (drone_pos[0] if drone_pos is not None else 0)
            dy = self.target_coords[1] - (drone_pos[1] if drone_pos is not None else 0)
            current_distance_to_target = math.sqrt(dx**2 + dy**2)

        # Timeout
        self.current_step += 1
        if self.current_step >= 2000:
            truncated = True  

        # Update state
        self.previous_health = current_health
        self.previous_distance_to_target = current_distance_to_target
        self.previous_action = np.array(action, dtype=np.float32)
        
        return obs, float(reward), terminated, truncated, {}
    
    def _get_observation(self):
        # Lidar
        raw_lidar = self.drone.lidar_values()
        lidar_data = np.zeros(181, dtype=np.float32) if raw_lidar is None else np.array(raw_lidar, dtype=np.float32)

        # Velocities
        v, w = self.drone.measured_velocity(), self.drone.measured_angular_velocity()
        if v is not None and w is not None:
            velocities = np.array([v[0]/100.0, v[1]/100.0, w/10.0], dtype=np.float32)
        else:
            velocities = np.zeros(3, dtype=np.float32)
            
        # Target info
        drone_pos = self.drone.measured_gps_position()
        drone_angle = self.drone.measured_compass_angle()
        
        if drone_pos is None or drone_angle is None or np.isnan(drone_angle):
            target_data = np.zeros(2, dtype=np.float32)
        else:
            dx, dy = self.target_coords[0] - drone_pos[0], self.target_coords[1] - drone_pos[1]
            distance = math.sqrt(dx**2 + dy**2)
            relative_angle = (math.atan2(dy, dx) - drone_angle + math.pi) % (2 * math.pi) - math.pi
            target_data = np.array([distance, relative_angle], dtype=np.float32)
        
        # Combine observations
        obs = np.concatenate((lidar_data, velocities, target_data, self.previous_action)).astype(np.float32)
        obs = np.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0)
        
        return obs if obs.shape == (189,) else np.zeros(189, dtype=np.float32)
