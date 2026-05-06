import random
from typing import Type

from swarm_rescue.simulation.drone.drone_abstract import DroneAbstract
from swarm_rescue.simulation.elements.rescue_center import RescueCenter
from swarm_rescue.simulation.gui_map.closed_playground import ClosedPlayground
from swarm_rescue.simulation.gui_map.map_abstract import MapAbstract
from swarm_rescue.maps.walls_final_2022_23 import add_walls, add_boxes
from swarm_rescue.simulation.utils.misc_data import MiscData

class MyTrainingMap10(MapAbstract):

    def __init__(self, drone_type: Type[DroneAbstract]):
        super().__init__(drone_type=drone_type)

        # PARAMETERS MAP
        self._size_area = (1819, 1350)

        self._rescue_center = RescueCenter(size=(293, 140))
        self._rescue_center_pos = ((-6, 63), 0)  # Attached to center middle wall

        self._number_drones = 1
        
        # Available free spawn positions for walls_final_2022_23
        available_spawn_positions = [
            (-750, 500),
            (-750, -500),
            (750, 500),
            (750, -500),
            (-400, -500),
            (400, -500),
            (0, 500),
            (-700, 0)
        ]
        
        self._drones_pos = [((random.choice(available_spawn_positions), 0)) for _ in range(self._number_drones)]
        self._drones = []

        self._playground = ClosedPlayground(size=self._size_area)

        self._playground.add(self._rescue_center, self._rescue_center_pos)

        add_walls(self._playground)
        add_boxes(self._playground)

        # POSITIONS OF THE DRONES
        misc_data = MiscData(size_area=self._size_area,
                             number_drones=self._number_drones,
                             max_timestep_limit=self._max_timestep_limit,
                             max_walltime_limit=self._max_walltime_limit)
        for i in range(self._number_drones):
            drone = drone_type(identifier=i, misc_data=misc_data)
            self._drones.append(drone)
            self._playground.add(drone, self._drones_pos[i])
