import os
import math
import numpy as np
import time
from stable_baselines3 import PPO

from swarm_rescue.simulation.drone.drone_abstract import DroneAbstract
from swarm_rescue.simulation.drone.controller import CommandsDict
from swarm_rescue.simulation.utils.pose import Pose
from swarm_rescue.solutions.my_solution.my_utils.occupancy_grid import OccupancyGrid


class MyDrone(DroneAbstract):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.iteration = 0
        self.estimated_pose = Pose()

        self.current_waypoint = None
        
        # Track previous action for observation
        self.previous_action = np.zeros(3, dtype=np.float32)

        # Initialize grid without sensors
        resolution = 10
        self.grid = OccupancyGrid(
            size_area_world=self.size_area,
            resolution=resolution
        )
        # LOAD THE TRAINED BRAIN
        print("Loading AI Brain...")
        script_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(script_dir, "my_drone_brain")
        self.rl_model = PPO.load(model_path)

    def define_message_for_all(self) -> None:
        """Define message for other drones."""
        pass

    def control(self) -> CommandsDict:
        """
        Define the control logic for the drone.
        The drone reads sensors and updates the map.
        """
        # 1. Read sensors & update map
        # Read sensors (drone controls this)
        lidar_dist = self.lidar_values()
        lidar_angles = self.lidar_rays_angles()
        
        # Update pose estimate
        self.estimated_pose = Pose(
            np.asarray(self.measured_gps_position()),
            self.measured_compass_angle()
        )
        
        # Pass sensor DATA to the grid (not sensor objects)
        self.grid.update_grid(self.estimated_pose, lidar_dist, lidar_angles)

        # Visualization
        if self.iteration % 10 == 0:
            self.grid.display_grid(self.estimated_pose)

        # 2. Recreate the EXACT same observation format used in training
        raw_lidar = self.lidar_values()
        if raw_lidar is None:
            raw_lidar = np.zeros(181)
        lidar_data = np.nan_to_num(np.array(raw_lidar, dtype=np.float32), nan=0.0, posinf=10.0, neginf=0.0)

        # --- NEW VELOCITY SENSORS ---
        # Fetch real physics data from the drone
        v = self.measured_velocity()
        w = self.measured_angular_velocity()
        
        if v is not None and w is not None:
            # We divide by 100 to normalize the numbers. Neural networks 
            # perform much better when inputs are between -1.0 and 1.0!
            velocities = np.array([v[0]/100.0, v[1]/100.0, w/10.0], dtype=np.float32)
        else:
            velocities = np.array([0.0, 0.0, 0.0], dtype=np.float32)

        # 3. Calculate DYNAMIC Target Data 
        drone_pos = self.estimated_pose.position
        drone_angle = self.estimated_pose.orientation
        
        # --- NEW: Calculate the current speed magnitude ---
        v = self.measured_velocity()
        if v is not None:
            # Using Pythagoras to get absolute speed from X and Y velocities
            current_speed = math.sqrt(v[0]**2 + v[1]**2)
        else:
            current_speed = 0.0
        
        # Ask the Occupancy Grid where the closest dark spot is!
        # TARGET STICKINESS: Only get a new waypoint if we actually reached the current one!
        # CONSTANTLY MOVING CARROT:
        # Recalculate the BFS path every 5 frames so the carrot slides smoothly ahead
        if self.current_waypoint is None or self.iteration % 5 == 0:
            self.current_waypoint = self.grid.get_target_coordinate(drone_pos, current_speed)
            
        target_coords = self.current_waypoint
        
        dx = target_coords[0] - drone_pos[0]
        dy = target_coords[1] - drone_pos[1]
        distance = math.sqrt(dx**2 + dy**2)

        absolute_angle_to_target = math.atan2(dy, dx)
        relative_angle = absolute_angle_to_target - drone_angle
        relative_angle = (relative_angle + math.pi) % (2 * math.pi) - math.pi
        
        target_data = np.array([distance, relative_angle], dtype=np.float32)

        # 4. Concatenate all 189 values!
        # 181 lidar + 3 velocities + 2 target data + 3 previous actions = 189
        obs = np.concatenate((lidar_data, velocities, target_data, self.previous_action)).astype(np.float32)
        
        # FINAL SAFETY NET: Clean up ANY rogue NaNs or Infinities across the whole array
        obs = np.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=0.0)
        
        # Fallback if the shape somehow still fails (prevents crash)
        if obs.shape != (189,):
            obs = np.zeros(189, dtype=np.float32)

        # 5. Ask the AI what to do
        action, _states = self.rl_model.predict(obs, deterministic=True)

        command: CommandsDict = {
            "forward": float(action[0]),
            "lateral": float(action[1]),
            "rotation": float(action[2]),
            "grasper": 0
        }
        
        # Store action for next iteration's observation
        self.previous_action = np.array([float(action[0]), float(action[1]), float(action[2])], dtype=np.float32)
        
        # ==========================================
        # DEBUGGING AND TIMEOUT BLOCK
        # ==========================================
        print(f"\n================ ITERATION {self.iteration} ================")
        print(f"1. ACTUAL POS:  x={drone_pos[0]:.2f}, y={drone_pos[1]:.2f}")
        print(f"2. VELOCITY:    vx={v[0]:.2f}, vy={v[1]:.2f} (Speed: {current_speed:.2f})")
        
        if self.current_waypoint is not None:
            dist_to_wp = math.sqrt((self.current_waypoint[0] - drone_pos[0])**2 + (self.current_waypoint[1] - drone_pos[1])**2)
            print(f"3. BFS TARGET:  x={self.current_waypoint[0]:.2f}, y={self.current_waypoint[1]:.2f} (Distance: {dist_to_wp:.2f})")
            
            if dist_to_wp < 0.1:
                print(">>> WARNING: BFS RETURNED THE DRONE's OWN POSITION! BFS IS STUCK! <<<")
                
        print(f"4. AI COMMAND:  Forward: {command['forward']:.2f}, Lateral: {command['lateral']:.2f}, Rot: {command['rotation']:.2f}")
        print("==================================================")

        # --- CHOOSE HOW YOU WANT TO PAUSE ---
        
        # Option 1: Slow Motion (wait 0.5 seconds between every frame)
        # time.sleep(0.5) 
        
        # Option 2: Manual Step (Simulation freezes until you press ENTER in the terminal)
        # input("Press ENTER in the terminal to step forward...")

        self.iteration += 1
        return command
