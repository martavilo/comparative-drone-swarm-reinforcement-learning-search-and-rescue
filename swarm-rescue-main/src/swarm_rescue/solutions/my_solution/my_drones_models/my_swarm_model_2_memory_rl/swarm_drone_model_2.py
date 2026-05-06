"""
SWARM MODEL 2: Memory RL - 3-drone swarm version
=================================================
- Each drone runs its own LSTM instance of the shared RecurrentPPO policy
- Observation: 197-dim (own 189 + relative pos/target of 2 other drones)
- LSTM state is per-instance (each drone has independent memory)
- Far random targets (15-25m) same as training task
"""

import os
import math
import numpy as np
from sb3_contrib import RecurrentPPO

from swarm_rescue.simulation.drone.drone_abstract import DroneAbstract
from swarm_rescue.simulation.drone.controller import CommandsDict
from swarm_rescue.simulation.utils.pose import Pose
from swarm_rescue.solutions.my_solution.my_utils.occupancy_grid import OccupancyGrid


class DroneSwarmModel2(DroneAbstract):
    """Swarm Model 2: each drone runs the shared LSTM policy with its own state."""

    _registry = {}
    _model_cache = None
    _shared_grid = None

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.iteration = 0
        self.estimated_pose = Pose()
        self.previous_action = np.zeros(3, dtype=np.float32)

        # Per-instance LSTM state
        self.lstm_states = None
        self.episode_starts = np.array([True])

        self.drone_id = len(DroneSwarmModel2._registry)
        DroneSwarmModel2._registry[self.drone_id] = {
            'pos': np.zeros(2, dtype=np.float64),
            'target': np.zeros(2, dtype=np.float64),
        }

        # Shared occupancy grid: drone 0 creates it, all others reuse it
        if DroneSwarmModel2._shared_grid is None:
            try:
                DroneSwarmModel2._shared_grid = OccupancyGrid(
                    size_area_world=self.size_area, resolution=10
                )
            except Exception:
                pass
        self.grid = DroneSwarmModel2._shared_grid

        self.target_coords = np.array([0.0, 0.0])

        if DroneSwarmModel2._model_cache is None:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            model_path = os.path.join(script_dir, "swarm_model_2_brain.zip")
            print(f"[SwarmModel2] Loading brain from {model_path}")
            DroneSwarmModel2._model_cache = RecurrentPPO.load(model_path, device="cpu")
            print(f"[SwarmModel2] ✓ Brain loaded (shared across drones)")

        self.rl_model = DroneSwarmModel2._model_cache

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

        # Update occupancy grid for visualisation
        if self.grid is not None and lidar_dist is not None:
            try:
                lidar_angles = np.linspace(-np.pi, np.pi, len(lidar_dist))
                self.grid.update_grid(
                    pose=self.estimated_pose,
                    lidar_dist=lidar_dist,
                    lidar_angles=lidar_angles
                )
                if self.iteration % 10 == 0 and self.drone_id == 0:
                    self.grid.display_grid(self.estimated_pose)
            except Exception:
                pass

        # Far random target (same as training), refresh every 100 steps
        if self.iteration % 100 == 0:
            angle = np.random.uniform(-math.pi, math.pi)
            dist = np.random.uniform(15.0, 25.0)
            self.target_coords = drone_pos + np.array([math.cos(angle) * dist, math.sin(angle) * dist])

        # Update registry
        DroneSwarmModel2._registry[self.drone_id]['pos'] = drone_pos.copy()
        DroneSwarmModel2._registry[self.drone_id]['target'] = self.target_coords.copy()

        obs = self._build_obs(lidar_dist, drone_pos, drone_angle)

        action, self.lstm_states = self.rl_model.predict(
            obs,
            state=self.lstm_states,
            episode_start=self.episode_starts,
            deterministic=True,
        )
        self.episode_starts = np.array([False])

        command: CommandsDict = {
            "forward": float(action[0]),
            "lateral": float(action[1]),
            "rotation": float(action[2]),
            "grasper": 0,
        }
        self.previous_action = np.array(action, dtype=np.float32)
        self.iteration += 1
        return command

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
        for did, state in sorted(DroneSwarmModel2._registry.items()):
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
