import numpy as np

from swarm_rescue.solutions.my_solution.my_utils.my_map import MyMap
from swarm_rescue.solutions.my_solution.my_drone import MyDrone
from swarm_rescue.simulation.gui_map.gui_sr import GuiSR

from swarm_rescue.solutions.my_solution.my_training.my_training_maps.my_training_map_01 import MyTrainingMap01
from swarm_rescue.solutions.my_solution.my_training.my_training_maps.my_training_map_02 import MyTrainingMap02
from swarm_rescue.solutions.my_solution.my_training.my_training_maps.my_training_map_03 import MyTrainingMap03
from swarm_rescue.solutions.my_solution.my_training.my_training_maps.my_training_map_04 import MyTrainingMap04
from swarm_rescue.solutions.my_solution.my_training.my_training_maps.my_training_map_05 import MyTrainingMap05
from swarm_rescue.solutions.my_solution.my_training.my_training_maps.my_training_map_06 import MyTrainingMap06
from swarm_rescue.solutions.my_solution.my_training.my_training_maps.my_training_map_07 import MyTrainingMap07
from swarm_rescue.solutions.my_solution.my_training.my_training_maps.my_training_map_08 import MyTrainingMap08
from swarm_rescue.solutions.my_solution.my_training.my_training_maps.my_training_map_09 import MyTrainingMap09
from swarm_rescue.solutions.my_solution.my_training.my_training_maps.my_training_map_10 import MyTrainingMap10

def main():
    # Randomly pick a map layout every time the drone spawns!
    map_choice = np.random.choice(["01", "02", "03", "04", "05", "06", "07", "08", "09", "10"])
    
    map_choice = "01"  # DEBUGGING: FIX MAP CHOICE TO TEST SPECIFIC MAPS
    
    if map_choice == "01":
        the_map = MyTrainingMap01(drone_type=MyDrone)
    elif map_choice == "02":
        the_map = MyTrainingMap02(drone_type=MyDrone)
    elif map_choice == "03":
        the_map = MyTrainingMap03(drone_type=MyDrone)
    elif map_choice == "04":
        the_map = MyTrainingMap04(drone_type=MyDrone)
    elif map_choice == "05":
        the_map = MyTrainingMap05(drone_type=MyDrone)
    elif map_choice == "06":
        the_map = MyTrainingMap06(drone_type=MyDrone)
    elif map_choice == "07":
        the_map = MyTrainingMap07(drone_type=MyDrone)
    elif map_choice == "08":
        the_map = MyTrainingMap08(drone_type=MyDrone)
    elif map_choice == "09":
        the_map = MyTrainingMap09(drone_type=MyDrone)
    else:  # map_choice == "10"
        the_map = MyTrainingMap10(drone_type=MyDrone)

    gui = GuiSR(the_map=the_map,
                use_keyboard=False,
                )
    gui.run()


if __name__ == '__main__':
    main()