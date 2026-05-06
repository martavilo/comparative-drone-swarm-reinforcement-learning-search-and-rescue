"""
Training Occupancy Grid
=======================
Simplified occupancy grid for training environments.
Uses same principles as my_utils/occupancy_grid.py but optimized for training.
"""

import numpy as np
import math
from swarm_rescue.simulation.utils.pose import Pose
from swarm_rescue.simulation.utils.constants import MAX_RANGE_LIDAR_SENSOR
from swarm_rescue.simulation.utils.grid import Grid


class TrainingOccupancyGrid(Grid):
    """
    Occupancy grid for training environments.
    Simplified version focused on BFS waypoint generation.
    """

    def __init__(self, size_area_world, resolution: float = 10):
        """
        Initialize the training occupancy grid.

        Args:
            size_area_world: Tuple (width, height) of the world
            resolution: Size of each grid cell in world units
        """
        super().__init__(size_area_world=size_area_world, resolution=resolution)
        self.zoomed_grid = np.zeros((self.x_max_grid, self.y_max_grid))
        self.exploration_counter = 0

    def update_grid(self, pose: Pose, lidar_dist, lidar_angles):
        """
        Update occupancy grid with sensor observations.

        Args:
            pose: Current drone pose (position + orientation)
            lidar_dist: numpy array of lidar distances
            lidar_angles: numpy array of lidar ray angles (relative to drone)
        """
        if lidar_dist is None or lidar_angles is None:
            return

        LIDAR_EVERY_N = 1
        EMPTY_ZONE_VALUE = -0.5
        OBSTACLE_ZONE_VALUE = 2.0
        FREE_ZONE_VALUE = -4.0
        THRESHOLD_MIN = -40
        THRESHOLD_MAX = 40

        # Downsample rays for efficiency
        lidar_dist = lidar_dist[::LIDAR_EVERY_N].copy()
        lidar_angles = lidar_angles[::LIDAR_EVERY_N].copy()

        drone_x, drone_y = pose.position[0], pose.position[1]
        drone_angle = pose.orientation

        for i, dist in enumerate(lidar_dist):
            if dist < 0 or dist > MAX_RANGE_LIDAR_SENSOR:
                continue

            # Ray angle in world frame
            ray_angle = drone_angle + lidar_angles[i]

            # Ray end point in world frame
            ray_end_x = drone_x + dist * math.cos(ray_angle)
            ray_end_y = drone_y + dist * math.sin(ray_angle)

            # Convert to grid coordinates using parent class method
            ray_end_gx, ray_end_gy = self._conv_world_to_grid(ray_end_x, ray_end_y)

            # Bresenham: trace from drone to ray end
            drone_gx, drone_gy = self._conv_world_to_grid(drone_x, drone_y)

            cells = self._bresenham_line(drone_gx, drone_gy, ray_end_gx, ray_end_gy)

            # Mark cells along ray as free
            for gx, gy in cells[:-1]:
                if 0 <= gx < self.x_max_grid and 0 <= gy < self.y_max_grid:
                    self.zoomed_grid[gx, gy] = max(self.zoomed_grid[gx, gy] + FREE_ZONE_VALUE,
                                                      THRESHOLD_MIN)

            # Mark hit cell as obstacle
            if 0 <= ray_end_gx < self.x_max_grid and 0 <= ray_end_gy < self.y_max_grid:
                self.zoomed_grid[ray_end_gx, ray_end_gy] = min(
                    self.zoomed_grid[ray_end_gx, ray_end_gy] + OBSTACLE_ZONE_VALUE,
                    THRESHOLD_MAX
                )

    def _bresenham_line(self, x0, y0, x1, y1):
        """Bresenham line algorithm to trace cells."""
        points = []
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy

        x, y = x0, y0
        while True:
            points.append((x, y))
            if x == x1 and y == y1:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x += sx
            if e2 < dx:
                err += dx
                y += sy
        return points

    def get_target_coordinate(self, drone_pos, current_speed=0.0):
        """
        Get next target waypoint using simple frontier-based algorithm.
        Finds closest unexplored cell and returns it as target.

        Args:
            drone_pos: Current drone position (x, y)
            current_speed: Current speed (unused in training)

        Returns:
            Tuple (target_x, target_y) or current position if no targets
        """
        # Drone grid position
        drone_gx, drone_gy = self._conv_world_to_grid(drone_pos[0], drone_pos[1])

        # Find unexplored cells (value close to 0)
        unexplored_mask = np.abs(self.zoomed_grid) < 1.0
        unexplored_coords = np.argwhere(unexplored_mask)

        if len(unexplored_coords) == 0:
            # No unexplored cells, pick random cell
            target_gx = np.random.randint(0, self.x_max_grid)
            target_gy = np.random.randint(0, self.y_max_grid)
        else:
            # Pick closest unexplored cell
            distances = np.sqrt((unexplored_coords[:, 0] - drone_gx) ** 2 +
                              (unexplored_coords[:, 1] - drone_gy) ** 2)
            closest_idx = np.argmin(distances)
            target_gx, target_gy = unexplored_coords[closest_idx]

        # Convert back to world coordinates using parent class method
        target_x, target_y = self._conv_grid_to_world(target_gx, target_gy)

        # Add some noise to encourage movement
        target_x += np.random.uniform(-self.resolution, self.resolution)
        target_y += np.random.uniform(-self.resolution, self.resolution)

        return np.array([target_x, target_y], dtype=np.float32)

    def get_exploration_reward(self):
        """Get reward bonus for exploration (number of explored cells)."""
        explored_mask = np.abs(self.zoomed_grid) > 0.5
        return float(np.sum(explored_mask)) / (self.x_max_grid * self.y_max_grid)
