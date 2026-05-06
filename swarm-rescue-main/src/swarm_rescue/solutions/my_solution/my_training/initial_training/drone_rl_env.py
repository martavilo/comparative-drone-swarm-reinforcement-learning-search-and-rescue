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

class DroneRLEnv(gym.Env):
    def __init__(self):
        super().__init__()
        
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(189,), dtype=np.float32)

        # ==========================================
        # THE MAP ARSENAL (Memory Leak Fix)
        # ==========================================
        print("Loading Map Arsenal into memory to prevent memory leaks...")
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
        
        # Pick a pre-loaded map from the Arsenal
        map_choice = np.random.choice(list(self.map_arsenal.keys()))
        self.the_map = self.map_arsenal[map_choice]
        
        # Reset the specific map's playground so the drone teleports back to spawn
        self.the_map._playground.reset() 
        self.drone = self.the_map._drones[0]
        
        # Initialize GPS for frame 1
        self.the_map._playground.step() 
        
        drone_pos = self.drone.measured_gps_position()
        if drone_pos is None: drone_pos = np.array([0.0, 0.0])
        
        # Spawn a single target 1.0 to 3.0 meters away
        angle = np.random.uniform(-math.pi, math.pi)
        dist = np.random.uniform(1.0, 3.0)
        self.target_coords = drone_pos + np.array([math.cos(angle)*dist, math.sin(angle)*dist])
        
        # Reset state variables
        self.previous_action = np.zeros(3, dtype=np.float32)
        self.previous_health = self.drone.drone_health
        self.current_step = 0
        self.targets_reached = 0
        
        obs = self._get_observation()
        self.previous_distance_to_target = obs[-5]

        return obs, {}

    def step(self, action):
        # 1. Move Drone
        command = {
            "forward": float(action[0]),
            "lateral": float(action[1]),
            "rotation": float(action[2]),
            "grasper": 0  
        }
        self.drone.external_command = command 
        self.the_map._playground.step()
        
        # 2. Read new state
        obs = self._get_observation()
        current_distance_to_target = obs[-5] 
        min_lidar_distance = float(np.min(obs[:181]))
        current_health = self.drone.drone_health

        reward = 0.0
        terminated = False
        truncated = False

        # RULE 1: Distance Delta (Positive for moving closer, negative for moving away)
        distance_delta = self.previous_distance_to_target - current_distance_to_target
        reward += float(distance_delta * 10.0) 

        # RULE 2: Small time penalty to force it to move
        reward -= 0.01 

        # RULE 3: ANTI-SPIN & ANTI-STALL PENALTY (NEW FEAR OF GETTING STUCK)
        # If the drone is not pressing the forward throttle (action[0] < 0.1),
        # we give it a heavy penalty. It CANNOT sit still anymore!
        if action[0] < 0.1:
            reward -= 0.05 

        # Penalty for lateral strafing and spinning
        reward -= abs(action[1]) * 0.02 
        reward -= abs(action[2]) * 0.02

        # RULE 4: PROXIMITY WARNING (SAFE SLIDING SCALE)
        # If the drone enters the 0.6m warning zone, calculate a penalty based on distance.
        # Closer to 0.25 = bigger penalty. Closer to 0.6 = smaller penalty.
        if 0.25 < min_lidar_distance < 0.4:
            
            # 1. How deep into the danger zone are we? (Max depth is 0.35m)
            danger_depth = 0.4 - min_lidar_distance
            
            # 2. Multiply by a small scaling factor to keep the economy stable
            # At 0.4m (edge), penalty is 0.0
            # At 0.25m (near death), penalty is 0.35 * 0.5 = 0.175
            proximity_penalty = danger_depth * 2.0 
            
            reward -= float(proximity_penalty)

        # RULE 5: CRASH / DEATH (Terminal State)
        # As you requested, if it loses health or lidar detects extreme proximity, it dies.
        if current_health < self.previous_health or min_lidar_distance <= 0.25:
            reward -= 100.0
            terminated = True

        # RULE 6: VICTORY (Continuous Survival)
        if current_distance_to_target < 0.5 and not terminated:
            self.targets_reached += 1
            
            # Incremental Reward: 50, 100, 150, 200...
            reward += float(50.0 * self.targets_reached)

            # Fetch the drone's current position so we know where to spawn the next target!
            drone_pos = self.drone.measured_gps_position()
            if drone_pos is None: 
                drone_pos = np.array([0.0, 0.0])
            
            # Spawn a NEW target! Do NOT end the episode.
            angle = np.random.uniform(-math.pi, math.pi)
            dist = np.random.uniform(1.0, 3.0)
            self.target_coords = drone_pos + np.array([math.cos(angle)*dist, math.sin(angle)*dist])
            
            # IMPORTANT: Recalculate distance immediately!
            # If we don't do this, the drone will think it suddenly moved 3 meters away 
            # and give itself a massive penalty on the next frame.
            dx = self.target_coords[0] - drone_pos[0]
            dy = self.target_coords[1] - drone_pos[1]
            current_distance_to_target = math.sqrt(dx**2 + dy**2)

        # Timeout Check
        self.current_step += 1
        if self.current_step >= 2000:
            truncated = True  

        # Cleanup
        self.previous_health = current_health
        self.previous_distance_to_target = current_distance_to_target
        self.previous_action = np.array(action, dtype=np.float32)
        
        return obs, float(reward), terminated, truncated, {}
    
    def _get_observation(self):
        # 1. Lidar
        raw_lidar = self.drone.lidar_values()
        lidar_data = np.zeros(181, dtype=np.float32) if raw_lidar is None else np.array(raw_lidar, dtype=np.float32)

        # 2. Velocities
        v, w = self.drone.measured_velocity(), self.drone.measured_angular_velocity()
        if v is not None and w is not None:
            velocities = np.array([v[0]/100.0, v[1]/100.0, w/10.0], dtype=np.float32)
        else:
            velocities = np.zeros(3, dtype=np.float32)
            
        # 3. Target
        drone_pos = self.drone.measured_gps_position()
        drone_angle = self.drone.measured_compass_angle()
        
        if drone_pos is None or drone_angle is None or np.isnan(drone_angle):
            target_data = np.zeros(2, dtype=np.float32)
        else:
            dx, dy = self.target_coords[0] - drone_pos[0], self.target_coords[1] - drone_pos[1]
            distance = math.sqrt(dx**2 + dy**2)
            relative_angle = (math.atan2(dy, dx) - drone_angle + math.pi) % (2 * math.pi) - math.pi
            target_data = np.array([distance, relative_angle], dtype=np.float32)
        
        # 4. Previous Action
        obs = np.concatenate((lidar_data, velocities, target_data, self.previous_action)).astype(np.float32)
        obs = np.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0)
        
        return obs if obs.shape == (189,) else np.zeros(189, dtype=np.float32)