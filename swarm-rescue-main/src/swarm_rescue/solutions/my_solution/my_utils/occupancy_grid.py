import numpy as np
import cv2
import math

from swarm_rescue.simulation.utils.pose import Pose
from swarm_rescue.simulation.utils.constants import MAX_RANGE_LIDAR_SENSOR
from swarm_rescue.simulation.utils.grid import Grid


class OccupancyGrid(Grid):
    """
    Occupancy grid for mapping the environment.
    Receives processed sensor data, does NOT control sensors.
    """

    def __init__(self, size_area_world, resolution: float):
        """
        Initialize the occupancy grid.

        Args:
            size_area_world: Tuple (width, height) of the world
            resolution: Size of each grid cell in world units
        """
        super().__init__(size_area_world=size_area_world,
                         resolution=resolution)

        self.zoomed_grid = np.empty((self.x_max_grid, self.y_max_grid))

        # DEBUGGING VARIABLES
        self.debug_path = []
        self.debug_waypoint = None

    def update_grid(self, pose: Pose, lidar_dist, lidar_angles):
        """
        Update occupancy grid with sensor observations.

        Args:
            pose: Current drone pose (position + orientation)
            lidar_dist: numpy array of lidar distances
            lidar_angles: numpy array of lidar ray angles
        """
        # Constants for Bayesian update
        LIDAR_EVERY_N = 1
        EMPTY_ZONE_VALUE = -0.5
        OBSTACLE_ZONE_VALUE = 2.0
        FREE_ZONE_VALUE = -4.0
        THRESHOLD_MIN = -40
        THRESHOLD_MAX = 40

        if lidar_dist is None:
            return

        # Downsample rays
        lidar_dist = lidar_dist[::LIDAR_EVERY_N].copy()
        lidar_angles = lidar_angles[::LIDAR_EVERY_N].copy()

        # Compute absolute angles and ray directions
        cos_rays = np.cos(lidar_angles + pose.orientation)
        sin_rays = np.sin(lidar_angles + pose.orientation)

        max_range = MAX_RANGE_LIDAR_SENSOR * 0.9

        # Mark free space along rays
        lidar_dist_clipped = np.minimum(lidar_dist, max_range)
        points_x = pose.position[0] + np.multiply(lidar_dist_clipped, cos_rays)
        points_y = pose.position[1] + np.multiply(lidar_dist_clipped, sin_rays)

        for pt_x, pt_y in zip(points_x, points_y):
            self.add_value_along_line(pose.position[0], pose.position[1],
                                      pt_x, pt_y,
                                      EMPTY_ZONE_VALUE)

        # Mark obstacles
        select_collision = lidar_dist < max_range
        obstacle_x = pose.position[0] + np.multiply(lidar_dist, cos_rays)
        obstacle_y = pose.position[1] + np.multiply(lidar_dist, sin_rays)

        obstacle_x = obstacle_x[select_collision]
        obstacle_y = obstacle_y[select_collision]
        self.add_points(obstacle_x, obstacle_y, OBSTACLE_ZONE_VALUE)

        # Mark drone position as free
        self.add_points(pose.position[0], pose.position[1], FREE_ZONE_VALUE)

        # Threshold
        self.grid = np.clip(self.grid, THRESHOLD_MIN, THRESHOLD_MAX)

    def get_target_coordinate(self, drone_pos, current_speed=0.0):
        """
        Uses Breadth-First Search (BFS) to find the shortest path through KNOWN FREE SPACE
        to the nearest UNEXPLORED area. Returns a waypoint along that path.
        """
        from collections import deque
        import cv2

        # ==========================================
        # 1. FIX THE COORDINATE CONVERSION 
        # ==========================================
        x_world, y_world = drone_pos[0], drone_pos[1]
        
        start_x_idx = int((x_world + self.size_area_world[0] / 2.0) / self.resolution)
        start_y_idx = int((-y_world + self.size_area_world[1] / 2.0) / self.resolution) 
        
        start_x_idx = max(0, min(self.x_max_grid - 1, start_x_idx))
        start_y_idx = max(0, min(self.y_max_grid - 1, start_y_idx))
        
        start_node = (start_x_idx, start_y_idx)

        # ==========================================
        # 2. LIGHTNING-FAST WALL INFLATION 
        # ==========================================
        obstacles = (self.grid >= 1.0).astype(np.uint8)
        
        desired_safety_radius = 55.0 
        padding = max(1, int(desired_safety_radius / self.resolution))
        
        kernel_size = padding * 2 + 1
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        danger_zone = cv2.dilate(obstacles, kernel, iterations=1)

        # ==========================================
        # 3. BREADTH-FIRST SEARCH (BFS) WITH FALLBACK
        # ==========================================
        # Added diagonals so the path is smoother and doesn't zig-zag
        directions = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)]

        def run_bfs(strict_safety=True):
            queue = deque([start_node])
            visited = np.zeros((self.x_max_grid, self.y_max_grid), dtype=bool)
            visited[start_x_idx, start_y_idx] = True
            
            parent_map = {start_node: None}
            target_node = None

            while queue:
                cx, cy = queue.popleft()
                cell_value = self.grid[cx, cy]
                
                # Found unexplored territory!
                if -0.2 < cell_value < 0.5:
                    target_node = (cx, cy)
                    break 

                    # Ignore tiny lidar shadow gaps near the walls. 
                    # We ONLY want to target safe, open unexplored spaces.
                    if danger_zone[cx, cy] == 0:
                        target_node = (cx, cy)
                        break
                    
                for dx, dy in directions:
                    nx, ny = cx + dx, cy + dy
                    
                    if 0 <= nx < self.x_max_grid and 0 <= ny < self.y_max_grid:
                        if not visited[nx, ny]:
                            # If strict_safety is True, we avoid danger_zone completely.
                            # If False, we only avoid hard walls (self.grid < 1.0).
                            is_safe = (danger_zone[nx, ny] == 0) if strict_safety else True
                            
                            if is_safe and self.grid[nx, ny] < 1.0:
                                visited[nx, ny] = True
                                parent_map[(nx, ny)] = (cx, cy)
                                queue.append((nx, ny))
                                
            return target_node, parent_map

        # First, try to find a perfectly safe path
        target_node, parent_map = run_bfs(strict_safety=True)
        
        # --- NEW: FALLBACK MECHANISM ---
        # If the drone is inside the danger zone OR needs to go through a narrow door, 
        # the safe BFS will fail. We immediately retry without the danger zone.
        if target_node is None:
            target_node, parent_map = run_bfs(strict_safety=False)

        # ==========================================
        # 4. RECONSTRUCT PATH & FIND CARROT
        # ==========================================
        if target_node is None:
            # If it STILL can't find a path, the map is fully explored!
            self.debug_path = []
            self.debug_waypoint = None
            return drone_pos 

        path = []
        curr = target_node
        while curr is not None:
            path.append(curr)
            curr = parent_map[curr]
            
        path.reverse() 

        min_lookahead = 3  
        max_lookahead = 15 
        speed_multiplier = 0.05 
        
        dynamic_lookahead = min_lookahead + int(current_speed * speed_multiplier)
        lookahead_cells = min(max_lookahead, dynamic_lookahead) 

        waypoint_node = path[min(lookahead_cells, len(path) - 1)]

        self.debug_path = path 
        self.debug_waypoint = waypoint_node

        # ==========================================
        # 5. CONVERT TARGET BACK TO REAL-WORLD GPS
        # ==========================================
        wp_x_grid, wp_y_grid = waypoint_node
        world_x = (wp_x_grid * self.resolution) - (self.size_area_world[0] / 2.0)
        world_y = -((wp_y_grid * self.resolution) - (self.size_area_world[1] / 2.0)) 
        
        return np.array([world_x, world_y])   
    
    def display_grid(self, pose, title="Occupancy Grid"):
        """Display the occupancy grid with JET colormap, drone pose, and BFS Path!"""
        # 1. Base image processing (Same as original grid.py to keep it beautiful!)
        img = self.grid.copy().T  # Transpose is crucial!
        
        # Normalize properly to 0-255 so the colormap works
        if img.max() != img.min():
            img = (img - img.min()) / (img.max() - img.min()) * 255
        img = np.uint8(img)
        
        # Apply the heatmap colors (Blue = unknown, Red = obstacles)
        color_grid = cv2.applyColorMap(src=img, colormap=cv2.COLORMAP_JET)

        # 2. Draw the Drone Position (Black Arrow)
        # We need the drone's position to see what it's doing relative to the path!
        pt1_x, pt1_y = self._conv_world_to_grid(pose.position[0], pose.position[1])
        # Project a point 2 meters forward to draw the direction the drone is facing
        pt2_x = pose.position[0] + math.cos(pose.orientation) * 2.0  
        pt2_y = pose.position[1] + math.sin(pose.orientation) * 2.0
        pt2_x, pt2_y = self._conv_world_to_grid(pt2_x, pt2_y)

        cv2.arrowedLine(color_grid, (int(pt1_x), int(pt1_y)), (int(pt2_x), int(pt2_y)),
                        color=(0, 0, 0), thickness=2, tipLength=0.3)

        # 3. Draw the BFS Path (Bright Green Line)
        if len(self.debug_path) > 1:
            for i in range(len(self.debug_path) - 1):
                # Because we transposed (.T) the image above, OpenCV (x, y) 
                # coordinates directly match our (grid_x, grid_y) indices!
                pt1 = (self.debug_path[i][0], self.debug_path[i][1]) 
                pt2 = (self.debug_path[i+1][0], self.debug_path[i+1][1])
                cv2.line(color_grid, pt1, pt2, (0, 255, 0), 1)

        # 4. Draw the "Carrot" Target Waypoint (Red Dot with White Border)
        if self.debug_waypoint is not None:
            wp = (self.debug_waypoint[0], self.debug_waypoint[1])
            cv2.circle(color_grid, wp, 3, (255, 255, 255), -1) # White outline
            cv2.circle(color_grid, wp, 2, (0, 0, 255), -1)   # Red center

        # 5. Make it bigger so we can actually see it!
        # Multiply the grid size by a factor of 3 so the window isn't tiny
        scale_factor = 3
        display_img = cv2.resize(color_grid, 
                                 (self.x_max_grid * scale_factor, self.y_max_grid * scale_factor), 
                                 interpolation=cv2.INTER_NEAREST)

        cv2.imshow(title, display_img)
        cv2.waitKey(1)
