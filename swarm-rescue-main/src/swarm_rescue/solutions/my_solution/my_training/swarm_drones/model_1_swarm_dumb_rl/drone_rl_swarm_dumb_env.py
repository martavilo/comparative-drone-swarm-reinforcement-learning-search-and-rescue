"""
MODEL 1: Swarm Dumb RL
======================
- Each drone independently follows nearby targets (1-3m)
- Observation includes other drones' relative positions
- Heavy inter-drone collision penalty teaches separation
"""

import math
import numpy as np
from swarm_rescue.solutions.my_solution.my_training.swarm_drones.base_swarm_env import BaseSwarmEnv


class SwarmDumbRLEnv(BaseSwarmEnv):
    """Swarm version of Model 1: Independent navigation + collision avoidance."""

    def __init__(self, num_drones: int = 3):
        super().__init__(num_drones)

    def _get_initial_target(self, drone_id: int, drone_pos: np.ndarray) -> np.ndarray:
        angle = np.random.uniform(-math.pi, math.pi)
        dist = np.random.uniform(1.0, 3.0)
        return drone_pos + np.array([math.cos(angle) * dist, math.sin(angle) * dist])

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

        # 1. Distance reward
        distance_delta = self.previous_distances[drone_id] - current_distance
        reward += distance_delta * 15.0

        # 2. Inter-drone collision penalty
        if drone_pos is not None:
            for j, other_drone in enumerate(self.drones):
                if j == drone_id:
                    continue
                other_pos = other_drone.measured_gps_position()
                if other_pos is not None:
                    dist_to_other = np.linalg.norm(np.array(other_pos) - drone_pos)
                    if dist_to_other < 0.5:
                        reward -= 100.0
                    elif dist_to_other < 1.5:
                        reward -= 10.0 * (1.5 - dist_to_other)

        # 3. Time penalty
        reward -= 0.005

        # 4. Anti-stall
        prev = self.previous_actions[drone_id]
        if abs(prev[0]) < 0.05:
            reward -= 0.02

        # 5. Target reached
        if current_distance < 0.5 and drone_pos is not None:
            reward += 30.0
            angle = np.random.uniform(-math.pi, math.pi)
            dist = np.random.uniform(1.0, 3.0)
            self.targets[drone_id] = drone_pos + np.array([math.cos(angle) * dist, math.sin(angle) * dist])

        # 6. Crash penalty
        current_health = drone.drone_health
        if current_health < self.previous_health[drone_id] or min_lidar <= 0.25:
            reward -= 50.0

        self.previous_distances[drone_id] = current_distance
        return reward
