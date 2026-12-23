# %%
import random
import time

# ANSI colors
GREEN = '\033[92m'
RED = '\033[91m'
YELLOW = '\033[93m'
RESET = '\033[0m'

# Environment setup
world_size = 20
treasure_pos = 19
obstacles = [5, 10, 15]  # initial positions of obstacles
obstacle_dirs = [1, -1, 1]  # directions they move each step

# Q-table: positions x actions (0=left,1=right)
q_table = [[0, 0] for _ in range(world_size)]

# Hyperparameters
alpha = 0.5
gamma = 0.9
epsilon = 0.2
episodes = 30

# Choose action: epsilon-greedy
def choose_action(position):
    if random.random() < epsilon:
        return random.choice([0, 1])
    return q_table[position].index(max(q_table[position]))

# Print world with agent, treasure, obstacles, and heatmap
def print_world(position):
    world = ['_'] * world_size
    world[treasure_pos] = 'T'
    for obs in obstacles:
        world[obs] = YELLOW + 'X' + RESET
    world[position] = 'A'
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
    max_steps = 200
    step = 0

    print(f"--- Episode {episode+1} ---")
    print_world(position)
    time.sleep(0.5)

    while position != treasure_pos and step < max_steps :
        action = choose_action(position)
        next_position = position + (1 if action == 1 else -1)
        next_position = max(0, min(world_size - 1, next_position))

        # Move obstacles
        for i in range(len(obstacles)):
            obstacles[i] += obstacle_dirs[i]
            if obstacles[i] <= 0 or obstacles[i] >= world_size - 1:
                obstacle_dirs[i] *= -1  # reverse direction

        # Check reward
        if next_position in obstacles:
            reward = -5
            next_position = position  # stay in place if hit
        elif next_position == treasure_pos:
            reward = 10
        else:
            reward = -1

        # Q-learning update
        q_table[position][action] += alpha * (
            reward + gamma * max(q_table[next_position]) - q_table[position][action]
        )

        position = next_position
        total_reward += reward
        step += 1

        print(step)
        print_world(position)
        time.sleep(0.2)

    print(f"Episode {episode+1} finished in {step} steps, total reward: {total_reward}\n")

# Final Q-table
print("=== Final Learned Q-table ===")
for i, q in enumerate(q_table):
    print(f"Position {i}: Left={q[0]:.2f}, Right={q[1]:.2f}")


# ✅ Highlights:

# Obstacles X move back and forth → agent must plan actions carefully.

# Treasure T still at the end → agent must balance risk vs reward.

# Heatmap shows the best action at each position in real-time.

# Reward shaping guides the agent to avoid obstacles and reach treasure efficiently.

# %%

# If many negative rewards accumulate near obstacles, early states get strongly negative Q-values.

# The agent avoids those positions, even if moving forward eventually leads to treasure.

# This is exactly why your agent is stuck around positions 0–6 in later episodes.

# 3. How to fix it

# Option A: Reset negative Q-values for starting positions periodically

# Prevent extremely negative values from “freezing” exploration.

# Option B: Reduce negative rewards for obstacles

# For example, instead of -5 per obstacle hit, use -1 or -2.

# This avoids Q-values becoming extremely negative.

# Option C: Add epsilon decay carefully

# If epsilon becomes too small too quickly, the agent stops exploring → stuck in local Q-value minima.

# Keep non-zero epsilon throughout training: epsilon = 0.1 or slowly decaying.

# Option D: Add maximum step per episode

# Safety net to terminate stuck episodes and prevent infinite loops.

# Option E: Random “teleport” / forced exploration

# Occasionally (e.g., 1% chance), force the agent to jump forward to escape negative Q-value traps.
