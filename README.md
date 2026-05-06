# Comparative Study of Drone Swarm Reinforcement Learning for Search and Rescue

Code for the Master's thesis: *Autonomous drone swarm navigation with reinforcement learning: a comparative study of three architectures in search-and-rescue scenarios* by Marta Viñas Lóbez. Three RL approaches are compared: plain RL, LSTM-based memory RL, and a hybrid RL+BFS planner.

The simulation environment is [Swarm-Rescue](https://github.com/emmanuel-battesti/swarm-rescue), an open-source framework for multi-drone research. All custom code for training, deployment, and evaluation lives in `swarm-rescue-main/src/swarm_rescue/solutions/my_solution/`.

Each approach is trained both as a single drone and as a cooperative swarm of three drones, and the results are compared in terms of exploration coverage, training efficiency, and navigation behaviour.
