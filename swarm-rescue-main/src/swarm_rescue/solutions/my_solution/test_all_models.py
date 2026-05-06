"""
Unified Test Solution for All 3 Models
========================================

This test script allows you to easily switch between the 3 different drone models:
- Model 1: Dumb RL (simple baseline, no grid)
- Model 2: Memory RL (LSTM exploration, no grid)
- Model 3: RL+BFS Hybrid (BFS planning + RL control, uses grid)

Usage:
    Change the MODEL_CHOICE variable below to:
    - "model_1" for Dumb RL
    - "model_2" for Memory RL
    - "model_3" for RL+BFS Hybrid
"""

import numpy as np
import sys

from swarm_rescue.solutions.my_solution.my_utils.my_map import MyMap
from swarm_rescue.simulation.gui_map.gui_sr import GuiSR

# Import all 3 model variants
from swarm_rescue.solutions.my_solution.my_drones_models.my_drone_model_1_dumb_rl import DroneModel1
from swarm_rescue.solutions.my_solution.my_drones_models.my_drone_model_2_memory_rl import DroneModel2
from swarm_rescue.solutions.my_solution.my_drones_models.my_drone_model_3_bfs_rl import DroneModel3

# Import training maps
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


# ==========================================
# CONFIGURATION: Choose which model to test
# ==========================================
MODEL_CHOICE = "model_3"  # Change to "model_1", "model_2", or "model_3"
MAP_CHOICE = "eval"         # Change to "01"-"10" for training maps, "eval" for the held-out evaluation map, or "random"

# ==========================================
# MODEL INFORMATION
# ==========================================
MODEL_INFO = {
    "model_1": {
        "name": "Dumb RL (Simple Baseline)",
        "description": "MlpPolicy - learns to follow nearby targets (1-3m)",
        "features": ["No memory", "No occupancy grid", "Fast convergence"],
        "drone_class": DroneModel1,
    },
    "model_2": {
        "name": "Memory RL (LSTM Exploration)",
        "description": "MlpLstmPolicy - learns implicit path planning with LSTM memory",
        "features": ["LSTM memory", "No occupancy grid", "Learns maze solving"],
        "drone_class": DroneModel2,
    },
    "model_3": {
        "name": "RL+BFS Hybrid (Production Model)",
        "description": "MlpPolicy + BFS - strategic planning + tactical control",
        "features": ["Occupancy grid", "BFS pathfinding", "Safe exploration"],
        "drone_class": DroneModel3,
    },
}


def main():
    # Validate model choice
    if MODEL_CHOICE not in MODEL_INFO:
        print(f"Error: MODEL_CHOICE '{MODEL_CHOICE}' not found.")
        print(f"Valid options: {', '.join(MODEL_INFO.keys())}")
        sys.exit(1)

    model_info = MODEL_INFO[MODEL_CHOICE]
    drone_class = model_info["drone_class"]

    # Print model information
    print("\n" + "="*70)
    print(f"TESTING: {model_info['name']}")
    print("="*70)
    print(f"Description: {model_info['description']}")
    print(f"Features: {', '.join(model_info['features'])}")
    print("="*70 + "\n")

    # Select map
    map_choice = MAP_CHOICE if MAP_CHOICE != "random" else np.random.choice(
        ["01", "02", "03", "04", "05", "06", "07", "08", "09", "10"]
    )

    maps = {
        "01": MyTrainingMap01,
        "02": MyTrainingMap02,
        "03": MyTrainingMap03,
        "04": MyTrainingMap04,
        "05": MyTrainingMap05,
        "06": MyTrainingMap06,
        "07": MyTrainingMap07,
        "08": MyTrainingMap08,
        "09": MyTrainingMap09,
        "10": MyTrainingMap10,
        "eval": MyMap,
    }

    if map_choice not in maps:
        print(f"Error: MAP_CHOICE '{map_choice}' not recognised. Valid: 01-10, eval, random")
        sys.exit(1)

    map_label = "evaluation map (MyMap)" if map_choice == "eval" else f"MyTrainingMap{map_choice}"
    print(f"Loading map: {map_label}\n")

    map_class = maps[map_choice]
    the_map = map_class(drone_type=drone_class)

    # Run simulation
    print(f"Starting simulation with {model_info['name']}...")
    print("Close the window to stop.\n")
    
    gui = GuiSR(
        the_map=the_map,
        use_keyboard=False,
    )
    gui.run()

    print(f"\nSimulation ended for {model_info['name']}")


if __name__ == '__main__':
    main()
