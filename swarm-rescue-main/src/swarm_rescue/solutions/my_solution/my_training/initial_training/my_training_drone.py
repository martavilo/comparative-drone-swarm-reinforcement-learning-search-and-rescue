import numpy as np

from swarm_rescue.simulation.drone.drone_abstract import DroneAbstract
from swarm_rescue.simulation.drone.controller import CommandsDict

class MyTrainingDrone(DroneAbstract):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        # This will hold the command from the Gym environment during training.
        self.external_command = None 

    def define_message_for_all(self) -> None:
        """Define message for other drones."""
        pass

    def control(self) -> CommandsDict:
        """
        Define the control logic for the drone.
        During training, we do NO heavy math or grid calculations.
        We simply return the PPO command.
        """
        # Read sensors so the RL environment can pull them later
        # (Though technically, the env pulls them directly using drone.lidar_values())
        
        # Safe fallback just in case the environment hasn't sent a command yet
        if self.external_command is None:
            return {
                "forward": 0.0,
                "lateral": 0.0,
                "rotation": 0.0,
                "grasper": 0
            }

        return self.external_command