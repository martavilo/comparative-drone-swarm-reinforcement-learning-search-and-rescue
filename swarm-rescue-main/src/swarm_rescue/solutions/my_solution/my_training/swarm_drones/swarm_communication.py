"""
Swarm Communication Protocol
=============================
Defines how drones share information during training and deployment.

Messages shared:
1. Occupancy Grid data (discovered obstacles, explored areas)
2. Target positions (where each drone is going)
3. Drone positions (for collision avoidance)
"""

import numpy as np
from typing import Dict, List, Tuple


class SwarmMessage:
    """Message format for inter-drone communication."""
    
    def __init__(self, drone_id: int):
        self.drone_id = drone_id
        self.position = np.array([0.0, 0.0])
        self.target_position = np.array([0.0, 0.0])
        self.grid_data = None  # Serialized occupancy grid
        self.timestamp = 0
    
    def to_dict(self) -> Dict:
        """Convert message to dictionary for serialization."""
        return {
            'drone_id': self.drone_id,
            'position': self.position,
            'target_position': self.target_position,
            'grid_data': self.grid_data,
            'timestamp': self.timestamp
        }


class SwarmCommunicationManager:
    """
    Manages inter-drone communication in the swarm.
    
    Responsibilities:
    1. Collect messages from all drones
    2. Merge occupancy grids (unified map)
    3. Coordinate target selection (avoid duplicates)
    4. Detect collision risks
    """
    
    def __init__(self, num_drones: int):
        self.num_drones = num_drones
        self.messages: Dict[int, SwarmMessage] = {}
        self.shared_grid = None  # Merged occupancy grid
        self.assigned_targets = {}  # {drone_id: target_position}
    
    def receive_message(self, message: SwarmMessage):
        """Receive message from a drone."""
        self.messages[message.drone_id] = message
    
    def broadcast_shared_grid(self):
        """
        Create a unified occupancy grid from all drone observations.
        All drones see the same merged map.
        """
        if not self.messages:
            return None
        
        # TODO: Implement grid merging logic
        # This would combine all drone grids into one shared representation
        return self.shared_grid
    
    def get_other_drones_positions(self, drone_id: int) -> List[Tuple[float, float]]:
        """Get positions of all OTHER drones (for collision avoidance)."""
        positions = []
        for did, msg in self.messages.items():
            if did != drone_id:
                positions.append(tuple(msg.position))
        return positions
    
    def get_assigned_targets(self) -> Dict[int, Tuple[float, float]]:
        """Get all assigned targets to avoid duplicates."""
        return self.assigned_targets
    
    def is_target_taken(self, target: Tuple[float, float], tolerance: float = 1.0) -> bool:
        """Check if another drone is already pursuing this target."""
        for drone_id, assigned_target in self.assigned_targets.items():
            dist = np.linalg.norm(np.array(target) - np.array(assigned_target))
            if dist < tolerance:
                return True
        return False


def extract_swarm_observation(
    drone_observations: Dict[int, np.ndarray],
    drone_positions: Dict[int, np.ndarray],
    drone_targets: Dict[int, np.ndarray],
    reference_drone_id: int
) -> np.ndarray:
    """
    Build a swarm observation for a drone that includes:
    - Own lidar/velocity/target data
    - Relative positions of other drones
    - Relative positions of other drones' targets
    
    Args:
        drone_observations: {drone_id: observation_array}
        drone_positions: {drone_id: position}
        drone_targets: {drone_id: target_position}
        reference_drone_id: which drone we're building observation for
    
    Returns:
        Expanded observation array including swarm context
    """
    own_obs = drone_observations[reference_drone_id].copy()
    
    # Add other drones' relative positions
    own_pos = drone_positions[reference_drone_id]
    
    other_drone_info = []
    for drone_id in sorted(drone_observations.keys()):
        if drone_id != reference_drone_id:
            other_pos = drone_positions[drone_id]
            other_target = drone_targets[drone_id]
            
            # Relative position to other drone
            rel_pos = other_pos - own_pos
            other_drone_info.extend([rel_pos[0], rel_pos[1]])
            
            # Relative position to other drone's target
            rel_target = other_target - own_pos
            other_drone_info.extend([rel_target[0], rel_target[1]])
    
    # Concatenate with own observation
    swarm_obs = np.concatenate([
        own_obs,
        np.array(other_drone_info, dtype=np.float32)
    ]).astype(np.float32)
    
    return swarm_obs
