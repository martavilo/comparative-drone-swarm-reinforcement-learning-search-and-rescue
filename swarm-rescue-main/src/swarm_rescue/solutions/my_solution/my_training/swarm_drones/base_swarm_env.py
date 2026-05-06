"""
Base Swarm RL Environment
==========================
Round-robin parameter sharing: each SB3 step controls ONE drone.
All drones share the same policy (CTDE paradigm).

Observation (197-dim for 3 drones):
  - 181 lidar values
  - 3 velocity components
  - 2 target info (distance, relative angle)
  - 3 previous action
  - 4 per other drone: rel_pos (2) + rel_target (2)  → 4×2 = 8 for 3 drones
  Total: 189 + 8 = 197

Action (3-dim): [forward, lateral, rotation] in [-1, 1]
"""

import math
import numpy as np
import gymnasium as gym
from gymnasium import spaces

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
from swarm_rescue.simulation.utils.pose import Pose


class BaseSwarmEnv(gym.Env):
    """
    Multi-drone training with parameter sharing.

    Subclasses implement:
      - _get_initial_target(drone_id, drone_pos) -> np.ndarray
      - _calculate_reward_for_drone(drone_id) -> float
      - _update_target_for_drone(drone_id)  [optional hook]
    """

    def __init__(self, num_drones: int = 3):
        super().__init__()

        self.num_drones = num_drones
        self.max_steps = 2000

        # 189 per-drone + 4 per other drone
        self.base_obs_dim = 189
        self.obs_dim = self.base_obs_dim + (num_drones - 1) * 4

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32
        )

        print(f"Loading all training maps for {num_drones}-drone swarm...")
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
            "10": MyTrainingMap10(drone_type=MyTrainingDrone),
        }

        # Per-drone state (populated in reset)
        self.the_map = None
        self.drones = []
        self.grids = {}
        self.targets = {}
        self.previous_distances = {}
        self.previous_health = {}
        self.previous_actions = {}
        self.active_drone_idx = 0
        self.current_step = 0

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        map_choice = np.random.choice(list(self.map_arsenal.keys()))
        self.the_map = self.map_arsenal[map_choice]
        self.the_map._playground.reset()
        self.the_map._playground.step()  # prime GPS

        self.drones = self.the_map._drones[:self.num_drones]
        self.active_drone_idx = 0
        self.current_step = 0

        self.grids = {}
        self.targets = {}
        self.previous_distances = {}
        self.previous_health = {}
        self.previous_actions = {}

        for i, drone in enumerate(self.drones):
            self.grids[i] = TrainingOccupancyGrid(
                size_area_world=self.the_map._size_area,
                resolution=10
            )
            drone_pos = drone.measured_gps_position()
            if drone_pos is None:
                drone_pos = np.array([0.0, 0.0])
            else:
                drone_pos = np.array(drone_pos, dtype=np.float64)

            self.targets[i] = self._get_initial_target(i, drone_pos)
            self.previous_health[i] = drone.drone_health
            self.previous_actions[i] = np.zeros(3, dtype=np.float32)

            dx = self.targets[i][0] - drone_pos[0]
            dy = self.targets[i][1] - drone_pos[1]
            self.previous_distances[i] = math.sqrt(dx**2 + dy**2)

        obs = self._build_swarm_obs(0)
        return obs, {}

    def step(self, action):
        action = np.array(action, dtype=np.float32)
        active = self.active_drone_idx

        # Apply action to active drone; carry previous actions for others
        for j, drone in enumerate(self.drones):
            cmd_vec = action if j == active else self.previous_actions[j]
            drone.external_command = {
                "forward": float(cmd_vec[0]),
                "lateral": float(cmd_vec[1]),
                "rotation": float(cmd_vec[2]),
                "grasper": 0,
            }

        self.the_map._playground.step()

        # Update occupancy grid for active drone
        self._update_drone_grid(active)

        # Let subclass refresh the target for this drone
        self._update_target_for_drone(active)

        # Compute reward (subclass-specific), then update shared state
        reward = self._calculate_reward_for_drone(active)
        self.previous_actions[active] = action.copy()
        self.current_step += 1

        terminated = self._is_drone_crashed(active)
        truncated = self.current_step >= self.max_steps

        # Rotate to next drone
        self.active_drone_idx = (self.active_drone_idx + 1) % len(self.drones)
        obs = self._build_swarm_obs(self.active_drone_idx)

        return obs, float(reward), terminated, truncated, {}

    # ------------------------------------------------------------------
    # Observation builder
    # ------------------------------------------------------------------

    def _build_swarm_obs(self, drone_id: int) -> np.ndarray:
        """Build 197-dim observation: own 189 + 4 per other drone."""
        drone = self.drones[drone_id]

        # Lidar (181)
        lidar_dist = drone.lidar_values()
        if lidar_dist is None:
            lidar_data = np.zeros(181, dtype=np.float32)
        else:
            lidar_data = np.nan_to_num(
                np.array(lidar_dist, dtype=np.float32),
                nan=0.0, posinf=10.0, neginf=0.0
            )

        # Velocity (3)
        v = drone.measured_velocity()
        w = drone.measured_angular_velocity()
        if v is not None and w is not None:
            velocities = np.array([v[0] / 100.0, v[1] / 100.0, w / 10.0], dtype=np.float32)
        else:
            velocities = np.zeros(3, dtype=np.float32)

        # Target (2)
        drone_pos = drone.measured_gps_position()
        drone_angle = drone.measured_compass_angle()
        if drone_pos is not None and drone_angle is not None:
            drone_pos = np.array(drone_pos, dtype=np.float64)
            dx = self.targets[drone_id][0] - drone_pos[0]
            dy = self.targets[drone_id][1] - drone_pos[1]
            distance = math.sqrt(dx**2 + dy**2)
            rel_angle = math.atan2(dy, dx) - drone_angle
            rel_angle = (rel_angle + math.pi) % (2 * math.pi) - math.pi
            target_data = np.array([distance, rel_angle], dtype=np.float32)
        else:
            drone_pos = np.zeros(2, dtype=np.float64)
            target_data = np.zeros(2, dtype=np.float32)

        # Previous action (3)
        single_obs = np.concatenate([
            lidar_data, velocities, target_data, self.previous_actions[drone_id]
        ])  # 189

        # Other drones context (4 per other drone)
        other_info = []
        for j in range(len(self.drones)):
            if j == drone_id:
                continue
            other_pos = self.drones[j].measured_gps_position()
            if other_pos is None:
                other_pos = np.zeros(2, dtype=np.float64)
            else:
                other_pos = np.array(other_pos, dtype=np.float64)
            rel_pos = other_pos - drone_pos
            rel_target = self.targets[j] - drone_pos
            other_info.extend([rel_pos[0], rel_pos[1], rel_target[0], rel_target[1]])

        obs = np.concatenate([single_obs, np.array(other_info, dtype=np.float32)]).astype(np.float32)
        obs = np.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=0.0)

        if len(obs) != self.obs_dim:
            padded = np.zeros(self.obs_dim, dtype=np.float32)
            padded[:min(len(obs), self.obs_dim)] = obs[:min(len(obs), self.obs_dim)]
            return padded

        return obs

    # ------------------------------------------------------------------
    # Grid utilities
    # ------------------------------------------------------------------

    def _update_drone_grid(self, drone_id: int):
        """Update the occupancy grid for a single drone from its lidar."""
        drone = self.drones[drone_id]
        lidar_dist = drone.lidar_values()
        if lidar_dist is None:
            return
        drone_pos = drone.measured_gps_position()
        drone_angle = drone.measured_compass_angle()
        if drone_pos is None or drone_angle is None:
            return
        pose = Pose(np.asarray(drone_pos), drone_angle)
        lidar_angles = np.linspace(-np.pi, np.pi, len(lidar_dist))
        try:
            self.grids[drone_id].update_grid(pose, lidar_dist, lidar_angles)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Crash detection
    # ------------------------------------------------------------------

    def _is_drone_crashed(self, drone_id: int) -> bool:
        drone = self.drones[drone_id]
        lidar_dist = drone.lidar_values()
        min_lidar = float(np.min(lidar_dist)) if lidar_dist is not None else 10.0
        current_health = drone.drone_health
        crashed = (current_health < self.previous_health[drone_id]) or (min_lidar <= 0.25)
        self.previous_health[drone_id] = current_health
        return crashed

    # ------------------------------------------------------------------
    # Abstract / overrideable methods
    # ------------------------------------------------------------------

    def _get_initial_target(self, drone_id: int, drone_pos: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _calculate_reward_for_drone(self, drone_id: int) -> float:
        raise NotImplementedError

    def _update_target_for_drone(self, drone_id: int):
        """Hook for subclasses to refresh the target after each step. Default: no-op."""
        pass
