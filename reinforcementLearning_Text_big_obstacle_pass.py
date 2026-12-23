# %%
import random
import time
import numpy as np

# ANSI colors
GREEN = '\033[92m'
RED = '\033[91m'
YELLOW = '\033[93m'
CYAN = '\033[96m'
RESET = '\033[0m'

# Environment
world_size = 20
treasure_pos = 19
obstacles = [5, 10, 15]
obstacle_dirs = [1, -1, 1]

# Agent
position = 0

# Q-table
q_table = np.zeros((world_size, 2))  # positions x actions (0=left,1=right)

# Hyperparameters
alpha = 0.5
gamma = 0.9
epsilon = 0.2
episodes = 30
max_steps = 200  # safety cap

def choose_action(pos):
    if random.random() < epsilon:
        return random.choice([0, 1])
    return q_table[pos].argmax()

def print_world(pos):
    world = ['_'] * world_size
    world[treasure_pos] = CYAN + 'T' + RESET
    for obs in obstacles:
        world[obs] = YELLOW + 'X' + RESET
    world[pos] = 'A'
    print("World:  ", ' '.join(world))

    heatmap = ''
    for q in q_table:
        if q[0] > q[1]:
            heatmap += f"{GREEN}L{q[0]:.1f}{RESET} "
        elif q[1] > q[0]:
            heatmap += f"{GREEN}R{q[1]:.1f}{RESET} "
        else:
            heatmap += f"{RED}-{q[0]:.1f}{RESET} "
    print("Heatmap:", heatmap)
    print("\n")

# Training loop
for episode in range(episodes):
    position = 0
    total_reward = 0
    step = 0
    done = False

    print(f"--- Episode {episode+1} ---")
    print_world(position)
    time.sleep(0.5)

    while not done and step < max_steps:
        step += 1
        action = choose_action(position)
        next_pos = position + (1 if action == 1 else -1)
        next_pos = max(0, min(world_size - 1, next_pos))

        # Move obstacles
        for i in range(len(obstacles)):
            obstacles[i] += obstacle_dirs[i]
            if obstacles[i] <= 0 or obstacles[i] >= world_size - 1:
                obstacle_dirs[i] *= -1


        # Reward logic
        if next_pos in obstacles:
            reward = -5  # penalty but agent can move
        elif next_pos == treasure_pos:
            reward = 10
            done = True
        else:
            reward = -1

        # Q-learning update
        q_table[position][action] += alpha * (
            reward + gamma * max(q_table[next_pos]) - q_table[position][action]
        )

        position = next_pos
        total_reward += reward

        print(step)
        print_world(position)
        time.sleep(0.2)

    print(f"Episode {episode+1} finished in {step} steps, total reward: {total_reward}\n")


# Final Q-table
print("=== Final Learned Q-table ===")
for i, q in enumerate(q_table):
    print(f"Position {i}: Left={q[0]:.2f}, Right={q[1]:.2f}")
