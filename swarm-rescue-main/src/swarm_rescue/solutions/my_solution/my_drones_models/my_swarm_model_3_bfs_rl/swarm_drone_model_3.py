"""
SWARM MODEL 3: RL + BFS - 3-drone swarm version
================================================
- Each drone uses the shared occupancy grid + BFS for target selection
- Cooperative: avoids targeting the same BFS waypoint as another drone
- Observation: 197-dim (own 189 + relative pos/target of 2 other drones)
- Display: single window showing all 3 drones' positions and BFS paths
"""

import os
import math
import numpy as np
import cv2
from stable_baselines3 import PPO

from swarm_rescue.simulation.drone.drone_abstract import DroneAbstract
from swarm_rescue.simulation.drone.controller import CommandsDict
from swarm_rescue.simulation.utils.pose import Pose
from swarm_rescue.solutions.my_solution.my_utils.occupancy_grid import OccupancyGrid

# BGR colours per drone: black, blue, orange
_DRONE_COLOURS = [(0, 0, 0), (200, 80, 0), (0, 140, 255)]


class DroneSwarmModel3(DroneAbstract):
    """Swarm Model 3: each drone uses BFS + shared registry for cooperative navigation."""

    _registry = {}   # {drone_id: {pos, target, pose, path, waypoint}}
    _model_cache = None
    _shared_grid = None

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.iteration = 0
        self.estimated_pose = Pose()
        self.previous_action = np.zeros(3, dtype=np.float32)

        self.drone_id = len(DroneSwarmModel3._registry)
        DroneSwarmModel3._registry[self.drone_id] = {
            'pos': np.zeros(2, dtype=np.float64),
            'target': np.zeros(2, dtype=np.float64),
            'pose': None,
            'path': [],
            'waypoint': None,
        }

        # Shared grid: drone 0 creates it, all reuse
        if DroneSwarmModel3._shared_grid is None:
            try:
                DroneSwarmModel3._shared_grid = OccupancyGrid(
                    size_area_world=self.size_area, resolution=10
                )
                print(f"[SwarmModel3 #{self.drone_id}] ✓ Shared grid initialised")
            except Exception as e:
                print(f"[SwarmModel3 #{self.drone_id}] ✗ Grid init failed: {e}")
        self.grid = DroneSwarmModel3._shared_grid

        self.target_coords = np.array([0.0, 0.0])

        if DroneSwarmModel3._model_cache is None:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            model_path = os.path.join(script_dir, "swarm_model_3_brain.zip")
            print(f"[SwarmModel3] Loading brain from {model_path}")
            DroneSwarmModel3._model_cache = PPO.load(model_path, device="cpu")
            print(f"[SwarmModel3] ✓ Brain loaded")

        self.rl_model = DroneSwarmModel3._model_cache

    def define_message_for_all(self) -> None:
        pass

    def control(self) -> CommandsDict:
        lidar_dist = self.lidar_values()

        gps_pos = self.measured_gps_position()
        compass_angle = self.measured_compass_angle()
        if gps_pos is not None and compass_angle is not None:
            self.estimated_pose = Pose(np.asarray(gps_pos), compass_angle)

        drone_pos = np.array(self.estimated_pose.position, dtype=np.float64)
        drone_angle = self.estimated_pose.orientation

        if self.grid is not None and lidar_dist is not None:
            try:
                lidar_angles = np.linspace(-np.pi, np.pi, len(lidar_dist))
                self.grid.update_grid(
                    pose=self.estimated_pose,
                    lidar_dist=lidar_dist,
                    lidar_angles=lidar_angles
                )

                # BFS every 5 frames
                if self.iteration % 5 == 0:
                    v = self.measured_velocity()
                    speed = float(np.linalg.norm(v)) if v is not None else 0.0
                    candidate = self.grid.get_target_coordinate(drone_pos, current_speed=speed)

                    # Save this drone's path IMMEDIATELY before another drone's BFS overwrites it
                    DroneSwarmModel3._registry[self.drone_id]['path'] = list(self.grid.debug_path)
                    DroneSwarmModel3._registry[self.drone_id]['waypoint'] = self.grid.debug_waypoint

                    if candidate is not None:
                        taken = False
                        for did, state in DroneSwarmModel3._registry.items():
                            if did == self.drone_id:
                                continue
                            if np.linalg.norm(np.array(candidate) - state['target']) < 2.0:
                                taken = True
                                break
                        if not taken:
                            self.target_coords = candidate

            except Exception as e:
                print(f"[SwarmModel3 #{self.drone_id}] BFS error: {e}")

        # Update registry with latest pose
        DroneSwarmModel3._registry[self.drone_id]['pos'] = drone_pos.copy()
        DroneSwarmModel3._registry[self.drone_id]['target'] = self.target_coords.copy()
        DroneSwarmModel3._registry[self.drone_id]['pose'] = self.estimated_pose

        # Drone 0 renders the merged view for all drones
        if self.drone_id == 0 and self.iteration % 10 == 0 and self.grid is not None:
            self._display_all_drones()

        obs = self._build_obs(lidar_dist, drone_pos, drone_angle)
        action, _ = self.rl_model.predict(obs, deterministic=True)

        command: CommandsDict = {
            "forward": float(action[0]),
            "lateral": float(action[1]),
            "rotation": float(action[2]),
            "grasper": 0,
        }
        self.previous_action = np.array(action, dtype=np.float32)
        self.iteration += 1
        return command

    def _display_all_drones(self):
        """Render the shared grid with each drone's arrow and BFS path in a distinct colour."""
        img = self.grid.grid.copy().T
        if img.max() != img.min():
            img = (img - img.min()) / (img.max() - img.min()) * 255
        img = np.uint8(img)
        color_grid = cv2.applyColorMap(img, cv2.COLORMAP_JET)

        for did, state in sorted(DroneSwarmModel3._registry.items()):
            colour = _DRONE_COLOURS[did % len(_DRONE_COLOURS)]
            pose = state.get('pose')
            path = state.get('path', [])
            waypoint = state.get('waypoint')

            # Drone arrow
            if pose is not None:
                pt1_x, pt1_y = self.grid._conv_world_to_grid(
                    pose.position[0], pose.position[1]
                )
                pt2_world_x = pose.position[0] + math.cos(pose.orientation) * 2.0
                pt2_world_y = pose.position[1] + math.sin(pose.orientation) * 2.0
                pt2_x, pt2_y = self.grid._conv_world_to_grid(pt2_world_x, pt2_world_y)
                cv2.arrowedLine(
                    color_grid,
                    (int(pt1_x), int(pt1_y)),
                    (int(pt2_x), int(pt2_y)),
                    color=colour, thickness=2, tipLength=0.3
                )

            # BFS path
            if len(path) > 1:
                for i in range(len(path) - 1):
                    cv2.line(color_grid, path[i], path[i + 1], colour, 1)

            # BFS waypoint dot
            if waypoint is not None:
                cv2.circle(color_grid, waypoint, 3, (255, 255, 255), -1)
                cv2.circle(color_grid, waypoint, 2, colour, -1)

        scale = 3
        display = cv2.resize(
            color_grid,
            (self.grid.x_max_grid * scale, self.grid.y_max_grid * scale),
            interpolation=cv2.INTER_NEAREST
        )
        cv2.imshow("Occupancy Grid", display)
        cv2.waitKey(1)

    def _build_obs(self, lidar_dist, drone_pos, drone_angle) -> np.ndarray:
        if lidar_dist is None:
            lidar_data = np.zeros(181, dtype=np.float32)
        else:
            lidar_data = np.nan_to_num(np.array(lidar_dist, dtype=np.float32),
                                       nan=0.0, posinf=10.0, neginf=0.0)

        v = self.measured_velocity()
        w = self.measured_angular_velocity()
        if v is not None and w is not None:
            velocities = np.array([v[0] / 100.0, v[1] / 100.0, w / 10.0], dtype=np.float32)
        else:
            velocities = np.zeros(3, dtype=np.float32)

        dx = self.target_coords[0] - drone_pos[0]
        dy = self.target_coords[1] - drone_pos[1]
        distance = math.sqrt(dx**2 + dy**2)
        rel_angle = math.atan2(dy, dx) - drone_angle
        rel_angle = (rel_angle + math.pi) % (2 * math.pi) - math.pi
        target_data = np.array([distance, rel_angle], dtype=np.float32)

        single_obs = np.concatenate([lidar_data, velocities, target_data, self.previous_action])

        other_info = []
        for did, state in sorted(DroneSwarmModel3._registry.items()):
            if did == self.drone_id:
                continue
            rel_pos = state['pos'] - drone_pos
            rel_target = state['target'] - drone_pos
            other_info.extend([rel_pos[0], rel_pos[1], rel_target[0], rel_target[1]])

        while len(other_info) < 8:
            other_info.extend([0.0, 0.0, 0.0, 0.0])

        obs = np.concatenate([single_obs, np.array(other_info[:8], dtype=np.float32)]).astype(np.float32)
        obs = np.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=0.0)
        return obs
