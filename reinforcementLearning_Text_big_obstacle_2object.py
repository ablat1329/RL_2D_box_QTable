#%%

import random
import time
import numpy as np

# ANSI colors
GREEN = '\033[92m'
RED = '\033[91m'
YELLOW = '\033[93m'
CYAN = '\033[96m'
RESET = '\033[0m'

# Environment setup
world_size = 20
treasures = [15, 18]  # positions of treasures
obstacles = [5, 10]   # initial positions
obstacle_dirs = [1, -1]

# Agents
agents = ['A', 'B']
agent_positions = [0, 1]  # starting positions

# Q-tables for both agents
q_tables = [np.zeros((world_size, 2)), np.zeros((world_size, 2))]

# Hyperparameters
alpha = 0.5
gamma = 0.9
epsilon = 0.2
episodes = 20

def choose_action(agent_id, position):
    if random.random() < epsilon:
        return random.choice([0,1])
    return q_tables[agent_id][position].argmax()

def print_world():
    world = ['_'] * world_size
    for t in treasures:
        world[t] = CYAN + 'T' + RESET
    for o in obstacles:
        world[o] = YELLOW + 'X' + RESET
    for idx, pos in enumerate(agent_positions):
        world[pos] = agents[idx]
    print('World:  ', ' '.join(world))

    # Heatmaps
    for idx, q in enumerate(q_tables):
        heatmap = ''
        for pos_vals in q:
            if pos_vals[0] > pos_vals[1]:
                heatmap += f"{GREEN}L{pos_vals[0]:.1f}{RESET} "
            elif pos_vals[1] > pos_vals[0]:
                heatmap += f"{GREEN}R{pos_vals[1]:.1f}{RESET} "
            else:
                heatmap += f"{RED}-{pos_vals[0]:.1f}{RESET} "
        print(f"Agent {agents[idx]} heatmap:", heatmap)
    print("\n")

for episode in range(episodes):
    agent_positions = [0,1]
    treasures_pos = treasures.copy()
    print(f"--- Episode {episode+1} ---")
    print_world()
    time.sleep(0.5)

    done = False
    step = 0
    while not done:
        step += 1
        for agent_id in range(len(agents)):
            pos = agent_positions[agent_id]
            action = choose_action(agent_id, pos)
            next_pos = pos + (1 if action == 1 else -1)
            next_pos = max(0, min(world_size - 1, next_pos))

            # Move obstacles
            for i in range(len(obstacles)):
                obstacles[i] += obstacle_dirs[i]
                if obstacles[i] <=0 or obstacles[i] >= world_size-1:
                    obstacle_dirs[i] *= -1

            # Compute reward
            if next_pos in obstacles:
                reward = -5
                next_pos = pos
            elif next_pos in treasures_pos:
                reward = 10
                treasures_pos.remove(next_pos)
            else:
                reward = -1

            # Q-learning update
            q_tables[agent_id][pos][action] += alpha * (
                reward + gamma * np.max(q_tables[agent_id][next_pos]) - q_tables[agent_id][pos][action]
            )

            agent_positions[agent_id] = next_pos

        print_world()
        time.sleep(0.3)
        done = len(treasures_pos) == 0  # all treasures collected

    print(f"Episode {episode+1} finished in {step} steps\n")

# Final Q-tables
for idx, q in enumerate(q_tables):
    print(f"=== Agent {agents[idx]} Final Q-table ===")
    for i, pos_vals in enumerate(q):
        print(f"Position {i}: Left={pos_vals[0]:.2f}, Right={pos_vals[1]:.2f}")
