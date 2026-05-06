#!/bin/bash

# Script to train all three swarm RL models sequentially

echo "Starting training of Model 1: Swarm Dumb RL"
python model_1_swarm_dumb_rl/train_model_1_swarm_dumb_rl.py

echo "Model 1 training completed. Starting Model 2: Swarm Memory RL"
python model_2_swarm_memory_rl/train_model_2_swarm_memory_rl.py

echo "Model 2 training completed. Starting Model 3: Swarm BFS RL"
python model_3_swarm_bfs_rl/train_model_3_swarm_bfs_rl.py

echo "All swarm models training completed!"