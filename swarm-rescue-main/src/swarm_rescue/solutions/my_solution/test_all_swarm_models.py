"""
Test Script: Swarm Models (Experiment 2)
==========================================

Runs a 3-drone swarm using one of the three swarm-trained policies.
All three drones share the same neural network (parameter sharing / CTDE).

Usage:
    Change MODEL_CHOICE and MAP_CHOICE below, then run:
        python test_all_swarm_models.py

MODEL_CHOICE options:
    "swarm_1"  - Swarm Dumb RL  (PPO, nearby random targets)
    "swarm_2"  - Swarm Memory RL (RecurrentPPO, LSTM, far targets)
    "swarm_3"  - Swarm BFS RL   (PPO + BFS, cooperative waypoints)

MAP_CHOICE options: "01"-"10", "eval", "random"
"""

import numpy as np
import sys

from swarm_rescue.solutions.my_solution.my_utils.my_swarm_map import MySwarmMap
from swarm_rescue.simulation.gui_map.gui_sr import GuiSR

from swarm_rescue.solutions.my_solution.my_drones_models.my_swarm_model_1_dumb_rl.swarm_drone_model_1 import DroneSwarmModel1
from swarm_rescue.solutions.my_solution.my_drones_models.my_swarm_model_2_memory_rl.swarm_drone_model_2 import DroneSwarmModel2
from swarm_rescue.solutions.my_solution.my_drones_models.my_swarm_model_3_bfs_rl.swarm_drone_model_3 import DroneSwarmModel3


# ==========================================
# CONFIGURATION
# ==========================================
MODEL_CHOICE = "swarm_3"   # "swarm_1", "swarm_2", or "swarm_3"

# ==========================================
# MODEL INFO
# ==========================================
MODEL_INFO = {
    "swarm_1": {
        "name": "Swarm Dumb RL",
        "description": "PPO / MlpPolicy — 3 drones with nearby random targets, collision-aware",
        "features": ["3 drones", "No memory", "Random nearby targets (1-3m)", "300k steps"],
        "drone_class": DroneSwarmModel1,
    },
    "swarm_2": {
        "name": "Swarm Memory RL",
        "description": "RecurrentPPO / MlpLstmPolicy — LSTM learns implicit swarm coordination",
        "features": ["3 drones", "LSTM memory per drone", "Far targets (15-25m)", "2M steps"],
        "drone_class": DroneSwarmModel2,
    },
    "swarm_3": {
        "name": "Swarm BFS RL",
        "description": "PPO / MlpPolicy + BFS — cooperative pathfinding, shared target avoidance",
        "features": ["3 drones", "BFS per drone", "Cooperative target selection", "600k steps"],
        "drone_class": DroneSwarmModel3,
    },
}


def _clear_registries():
    """Reset class-level state between runs."""
    DroneSwarmModel1._registry.clear()
    DroneSwarmModel1._model_cache = None
    DroneSwarmModel1._shared_grid = None
    DroneSwarmModel2._registry.clear()
    DroneSwarmModel2._model_cache = None
    DroneSwarmModel2._shared_grid = None
    DroneSwarmModel3._registry.clear()
    DroneSwarmModel3._model_cache = None
    DroneSwarmModel3._shared_grid = None


def main():
    if MODEL_CHOICE not in MODEL_INFO:
        print(f"Error: MODEL_CHOICE '{MODEL_CHOICE}' not recognised.")
        print(f"Valid options: {', '.join(MODEL_INFO.keys())}")
        sys.exit(1)

    # Clear registries so IDs start from 0 each run
    _clear_registries()

    model_info = MODEL_INFO[MODEL_CHOICE]
    drone_class = model_info["drone_class"]

    print("\n" + "=" * 70)
    print(f"SWARM TEST: {model_info['name']}")
    print("=" * 70)
    print(f"Description: {model_info['description']}")
    print(f"Features: {', '.join(model_info['features'])}")
    print("=" * 70 + "\n")

    print("Loading MySwarmMap (3-drone evaluation arena)\n")
    the_map = MySwarmMap(drone_type=drone_class)

    print(f"Starting swarm simulation with {model_info['name']}...")
    print("Close the window to stop.\n")

    gui = GuiSR(the_map=the_map, use_keyboard=False)
    gui.run()

    print(f"\nSimulation ended for {model_info['name']}")


if __name__ == '__main__':
    main()
