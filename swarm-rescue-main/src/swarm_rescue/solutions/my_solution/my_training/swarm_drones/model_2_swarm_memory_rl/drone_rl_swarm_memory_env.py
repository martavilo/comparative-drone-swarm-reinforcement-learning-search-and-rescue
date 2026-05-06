"""
MODEL 2: Swarm Memory RL
========================
- LSTM learns implicit coordination with far targets (15-25m)
- Each drone sees positions of other drones
- LSTM memory learns to coordinate exploration, avoiding duplicates
"""

import math
import numpy as np
from swarm_rescue.solutions.my_solution.my_training.swarm_drones.base_swarm_env import BaseSwarmEnv


class SwarmMemoryRLEnv(BaseSwarmEnv):
    """Swarm version of Model 2: LSTM learns coordination with far targets."""

    def __init__(self, num_drones: int = 3):
        super().__init__(num_drones)
        self.target_update_steps = {}  # {drone_id: step_count}

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self.target_update_steps = {i: 0 for i in range(len(self.drones))}
        return obs, info

    def _get_initial_target(self, drone_id: int, drone_pos: np.ndarray) -> np.ndarray:
        angle = np.random.uniform(-math.pi, math.pi)
        dist = np.random.uniform(15.0, 25.0)
        return drone_pos + np.array([math.cos(angle) * dist, math.sin(angle) * dist])

    def _update_target_for_drone(self, drone_id: int):
        """Periodically refresh the far target."""
        self.target_update_steps[drone_id] = self.target_update_steps.get(drone_id, 0) + 1
        if self.target_update_steps[drone_id] % 100 == 0:
            drone_pos = self.drones[drone_id].measured_gps_position()
            if drone_pos is not None:
                angle = np.random.uniform(-math.pi, math.pi)
                dist = np.random.uniform(15.0, 25.0)
                self.targets[drone_id] = np.array(drone_pos) + np.array([
                    math.cos(angle) * dist, math.sin(angle) * dist
                ])

    def _calculate_reward_for_drone(self, drone_id: int) -> float:
        drone = self.drones[drone_id]
        reward = 0.0

        lidar_dist = drone.lidar_values()
        min_lidar = float(np.min(lidar_dist)) if lidar_dist is not None else 10.0

        drone_pos = drone.measured_gps_position()
        if drone_pos is not None:
            drone_pos = np.array(drone_pos, dtype=np.float64)
            dx = self.targets[drone_id][0] - drone_pos[0]
            dy = self.targets[drone_id][1] - drone_pos[1]
            current_distance = math.sqrt(dx**2 + dy**2)
        else:
            current_distance = self.previous_distances[drone_id]
            drone_pos = None

        # 1. Moderate distance reward (far targets are hard)
        distance_delta = self.previous_distances[drone_id] - current_distance
        reward += distance_delta * 8.0

        # 2. Swarm collision penalty + separation bonus
        if drone_pos is not None:
            for j, other_drone in enumerate(self.drones):
                if j == drone_id:
                    continue
                other_pos = other_drone.measured_gps_position()
                if other_pos is not None:
                    dist_to_other = np.linalg.norm(np.array(other_pos) - drone_pos)
                    if dist_to_other < 0.5:
                        reward -= 80.0
                    elif dist_to_other < 2.0:
                        reward -= 5.0 * (2.0 - dist_to_other)
                    else:
                        reward += 0.05  # Small bonus for good separation

        # 3. Time penalty
        reward -= 0.005

        # 4. Anti-stall
        prev = self.previous_actions[drone_id]
        if abs(prev[0]) < 0.05:
            reward -= 0.015

        # 5. Movement bonus
        v = drone.measured_velocity()
        if v is not None and np.linalg.norm(v) > 0.1:
            reward += 0.1

        # 6. Major bonus for reaching far target
        if current_distance < 0.5 and drone_pos is not None:
            reward += 100.0
            angle = np.random.uniform(-math.pi, math.pi)
            dist = np.random.uniform(15.0, 25.0)
            self.targets[drone_id] = drone_pos + np.array([math.cos(angle) * dist, math.sin(angle) * dist])

        # 7. Crash penalty
        current_health = drone.drone_health
        if current_health < self.previous_health[drone_id] or min_lidar <= 0.25:
            reward -= 40.0

        self.previous_distances[drone_id] = current_distance
        return reward
