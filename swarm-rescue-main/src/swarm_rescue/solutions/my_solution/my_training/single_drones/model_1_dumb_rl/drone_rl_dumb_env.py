"""
MODEL 1: Dumb RL Environment
============================
- No memory (MlpPolicy)
- No BFS integration
- Random targets 1-3 meters away
- Learns to follow waypoints only
- Simple baseline for comparison

This is what you currently train: a drone that learns to navigate
to nearby random targets. It doesn't explore or plan.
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


class DroneRLDumbEnv(gym.Env):
    """
    Dumb RL: Learns only to follow random nearby targets.
    No memory, no planning, no BFS.
    """
    
    def __init__(self):
        super().__init__()
        
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(189,), dtype=np.float32)

        # Pre-load all maps
        print("Loading all training maps (Dumb RL)...")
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
        
        self.target_coords = np.array([0.0, 0.0])
        self.previous_distance_to_target = 0.0
        self.previous_health = 0
        self.previous_action = np.zeros(3, dtype=np.float32)
        self.current_step = 0
        self.targets_reached = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Pick a random map
        map_choice = np.random.choice(list(self.map_arsenal.keys()))
        self.the_map = self.map_arsenal[map_choice]
        
        # Reset playground
        self.the_map._playground.reset() 
        self.drone = self.the_map._drones[0]
        
        # Initialize GPS
        self.the_map._playground.step() 
        
        drone_pos = self.drone.measured_gps_position()
        if drone_pos is None: 
            drone_pos = np.array([0.0, 0.0])
        
        # DUMB RL: Random targets 1-3 meters away (simple task)
        angle = np.random.uniform(-math.pi, math.pi)
        dist = np.random.uniform(1.0, 3.0)
        self.target_coords = drone_pos + np.array([math.cos(angle)*dist, math.sin(angle)*dist])
        
        # Reset state
        self.previous_action = np.zeros(3, dtype=np.float32)
        self.previous_health = self.drone.drone_health
        self.current_step = 0
        self.targets_reached = 0
        
        obs = self._get_observation()
        self.previous_distance_to_target = obs[-5]

        return obs, {}

    def step(self, action):
        # Execute action
        command = {
            "forward": float(action[0]),
            "lateral": float(action[1]),
            "rotation": float(action[2]),
            "grasper": 0  
        }
        self.drone.external_command = command 
        self.the_map._playground.step()
        
        # Get new observation
        obs = self._get_observation()
        current_distance_to_target = obs[-5] 
        min_lidar_distance = float(np.min(obs[:181]))
        current_health = self.drone.drone_health

        reward = 0.0
        terminated = False
        truncated = False

        # ============================================================
        # MODEL 1 REWARD SHAPING: Simple Waypoint Following
        # ============================================================
        # This model learns the EASIEST task: follow nearby targets (1-3m).
        # Reward should heavily reinforce consistent forward progress toward goal.
        # Since the task is simple, it can achieve high rewards naturally.
        # ============================================================

        # Reward 1: STRONG incentive for moving toward target
        # Distance delta is the main learning signal for this simple task.
        # Higher multiplier = stronger feedback about progress.
        distance_delta = self.previous_distance_to_target - current_distance_to_target
        reward += float(distance_delta * 15.0)  # Higher: 15 (vs 10 for other models)

        # Reward 2: Minimal time penalty (easier task = less pressure)
        # Don't rush the model; it has simple targets nearby.
        reward -= 0.005  # Lower: 0.005 (vs 0.01)

        # Reward 3: Gentle anti-stall (allow brief stops for navigation)
        # Close targets allow more precision, so permit some stopping.
        if action[0] < 0.05:  # Only penalize if nearly stationary
            reward -= 0.02  # Softer: 0.02 (vs 0.05)

        # Reward 4: Light turning penalty (short distances allow more maneuvering)
        # Close targets may require turns, don't discourage it heavily.
        reward -= abs(action[1]) * 0.01  # Light: 0.01 (vs 0.02)
        reward -= abs(action[2]) * 0.01  # Light: 0.01 (vs 0.02)

        # Reward 5: Proximity warning (prevent crashes on easy task)
        # Easy task should have low crash rate, but warn if approaching walls.
        if 0.25 < min_lidar_distance < 0.4:
            danger_depth = 0.4 - min_lidar_distance
            proximity_penalty = danger_depth * 2.0 
            reward -= float(proximity_penalty)

        # Reward 6: Crash penalty (terminate if collision)
        # Collisions end episode; this is a major negative.
        if current_health < self.previous_health or min_lidar_distance <= 0.25:
            reward -= 100.0  # High penalty: 100
            terminated = True

        # Reward 7: Target reached bonus (celebrate successes!)
        # Reaching targets is common here, so give steady rewards.
        if current_distance_to_target < 0.5 and not terminated:
            self.targets_reached += 1
            # Escalating bonus: more targets = increasingly positive reward.
            # This encourages continuous target reaching.
            reward += float(30.0 * self.targets_reached)  # Moderate: 30 (vs 50)

            drone_pos = self.drone.measured_gps_position()
            if drone_pos is None: 
                drone_pos = np.array([0.0, 0.0])
            
            # Spawn new random target
            angle = np.random.uniform(-math.pi, math.pi)
            dist = np.random.uniform(1.0, 3.0)
            self.target_coords = drone_pos + np.array([math.cos(angle)*dist, math.sin(angle)*dist])
            
            dx = self.target_coords[0] - drone_pos[0]
            dy = self.target_coords[1] - drone_pos[1]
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
