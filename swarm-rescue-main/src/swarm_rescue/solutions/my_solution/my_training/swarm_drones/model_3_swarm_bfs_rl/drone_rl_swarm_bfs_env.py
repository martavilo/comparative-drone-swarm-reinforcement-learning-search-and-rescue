"""
MODEL 3: Swarm RL + BFS
=======================
- BFS pathfinding for each drone using its own occupancy grid
- Cooperative target selection: avoids other drones' current targets
- Coordination bonus for maintaining spread formation
"""

import math
import numpy as np
from swarm_rescue.solutions.my_solution.my_training.swarm_drones.base_swarm_env import BaseSwarmEnv


class SwarmBFSRLEnv(BaseSwarmEnv):
    """Swarm version of Model 3: BFS + cooperative target selection."""

    def __init__(self, num_drones: int = 3):
        super().__init__(num_drones)

    def _get_initial_target(self, drone_id: int, drone_pos: np.ndarray) -> np.ndarray:
        try:
            target = self.grids[drone_id].get_target_coordinate(drone_pos)
            if target is not None:
                return target
        except Exception:
            pass
        angle = np.random.uniform(-math.pi, math.pi)
        dist = np.random.uniform(1.0, 3.0)
        return drone_pos + np.array([math.cos(angle) * dist, math.sin(angle) * dist])

    def _update_target_for_drone(self, drone_id: int):
        """Use BFS to assign a new target, avoiding other drones' targets."""
        drone = self.drones[drone_id]
        drone_pos = drone.measured_gps_position()
        if drone_pos is None:
            return
        drone_pos = np.array(drone_pos, dtype=np.float64)

        v = drone.measured_velocity()
        speed = float(np.linalg.norm(v)) if v is not None else 0.0

        try:
            target = self.grids[drone_id].get_target_coordinate(drone_pos, current_speed=speed)
        except Exception:
            target = None

        if target is not None:
            # Check if another drone is already heading to this area
            for j in range(len(self.drones)):
                if j == drone_id:
                    continue
                if np.linalg.norm(np.array(target) - self.targets[j]) < 2.0:
                    target = None  # Too close to another drone's target
                    break

        if target is None:
            angle = np.random.uniform(-math.pi, math.pi)
            dist = np.random.uniform(1.0, 3.0)
            target = drone_pos + np.array([math.cos(angle) * dist, math.sin(angle) * dist])

        self.targets[drone_id] = target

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

        # 1. Strong distance reward (BFS provides good paths)
        distance_delta = self.previous_distances[drone_id] - current_distance
        reward += distance_delta * 18.0

        # 2. Inter-drone collision penalty (critical)
        if drone_pos is not None:
            for j, other_drone in enumerate(self.drones):
                if j == drone_id:
                    continue
                other_pos = other_drone.measured_gps_position()
                if other_pos is not None:
                    dist_to_other = np.linalg.norm(np.array(other_pos) - drone_pos)
                    if dist_to_other < 0.5:
                        reward -= 150.0
                    elif dist_to_other < 1.5:
                        reward -= 20.0 * (1.5 - dist_to_other)

        # 3. Time penalty
        reward -= 0.008

        # 4. Penalise excessive turning (trust BFS)
        prev = self.previous_actions[drone_id]
        reward -= abs(prev[1]) * 0.05
        reward -= abs(prev[2]) * 0.05

        # 5. Enforce forward motion
        if prev[0] < 0.1:
            reward -= 0.03

        # 6. Waypoint reached bonus
        if current_distance < 0.5:
            reward += 50.0

        # 7. Crash penalty
        current_health = drone.drone_health
        if current_health < self.previous_health[drone_id] or min_lidar <= 0.25:
            reward -= 30.0

        # 8. Coordination bonus for good spread
        if drone_pos is not None:
            for j, other_drone in enumerate(self.drones):
                if j <= drone_id:  # avoid double-counting
                    continue
                other_pos = other_drone.measured_gps_position()
                if other_pos is not None:
                    dist = np.linalg.norm(np.array(other_pos) - drone_pos)
                    if 3.0 < dist < 15.0:
                        reward += 0.5

        self.previous_distances[drone_id] = current_distance
        return reward
