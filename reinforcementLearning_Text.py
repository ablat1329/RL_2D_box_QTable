# %%
import random
import time

# ANSI color codes
GREEN = '\033[92m'
RED = '\033[91m'
RESET = '\033[0m'

# Environment setup
world_size = 5
treasure_pos = 4

# Q-table: rows = positions, columns = actions (0=left, 1=right)
q_table = [[0, 0] for _ in range(world_size)]

# Hyperparameters
alpha = 0.5
gamma = 0.9
epsilon = 0.2
episodes = 20

# Helper function to choose an action
def choose_action(position):
    if random.random() < epsilon:
        return random.choice([0, 1])  # explore
    return q_table[position].index(max(q_table[position]))  # exploit

# Helper function to display the world with colored heatmap
def print_world_color(position):
    # World display
    world = ['_'] * world_size
    world[treasure_pos] = 'T'
    world[position] = 'A'
    print("World:  ", ' '.join(world))

    # Heatmap display
    heatmap = ''
    for q in q_table:
        if q[0] > q[1]:
            heatmap += f"{GREEN}L{q[0]:.1f}{RESET} "  # left better
        elif q[1] > q[0]:
            heatmap += f"{GREEN}R{q[1]:.1f}{RESET} "  # right better
        else:
            heatmap += f"{RED}-{q[0]:.1f}{RESET} "   # equal
    print("Heatmap:", heatmap)
    print("\n")

# Training loop
for episode in range(episodes):
    position = 0
    total_reward = 0
    step = 0

    print(f"--- Episode {episode+1} ---")
    print_world_color(position)
    time.sleep(0.5)

    while position != treasure_pos:
        action = choose_action(position)
        next_position = position + (1 if action == 1 else -1)
        next_position = max(0, min(world_size - 1, next_position))

        # Reward
        reward = 10 if next_position == treasure_pos else -1

        # Q-learning update
        q_table[position][action] = q_table[position][action] + alpha * (
            reward + gamma * max(q_table[next_position]) - q_table[position][action]
        )

        position = next_position
        total_reward += reward
        step += 1

        print_world_color(position)
        time.sleep(0.3)

    print(f"Episode {episode+1} finished in {step} steps with total reward {total_reward}\n")

# Final Q-table
print("=== Final Learned Q-table ===")
for i, q in enumerate(q_table):
    print(f"Position {i}: Left={q[0]:.2f}, Right={q[1]:.2f}")
