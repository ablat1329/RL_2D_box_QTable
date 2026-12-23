# %%
import random
import time

# ANSI color codes for terminal
GREEN = '\033[92m'
RED = '\033[91m'
RESET = '\033[0m'

# Bigger environment
world_size = 15
treasure_pos = 10  # last position

# Q-table: rows = positions, columns = actions (0=left, 1=right)
q_table = [[0, 0] for _ in range(world_size)]

# Hyperparameters
alpha = 0.5
gamma = 0.9
epsilon = 0.2
episodes = 30  # fewer episodes to watch visualization clearly

# Helper function to choose an action
def choose_action(position):
    if random.random() < epsilon:
        return random.choice([0, 1])
    return q_table[position].index(max(q_table[position]))

# Display the world with colored heatmap
def print_world(position):
    # Show world
    world = ['_'] * world_size
    world[treasure_pos] = 'T'
    world[position] = 'A'
    print("World:  ", ' '.join(world))

    # Show heatmap of best actions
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

    while position != treasure_pos and step < max_steps:
        action = choose_action(position)
        next_position = position + (1 if action == 1 else -1)
        next_position = max(0, min(world_size - 1, next_position))

        # Reward: +10 for treasure, -1 for other moves
        reward = 10 if next_position == treasure_pos else -1

        # Q-learning update
        q_table[position][action] += alpha * (
            reward + gamma * max(q_table[next_position]) - q_table[position][action]
        )

        position = next_position
        total_reward += reward
        step += 1

        print_world(position)
        time.sleep(0.2)

    print(f"Episode {episode+1} finished in {step} steps with total reward {total_reward}\n")

# Final Q-table
print("=== Final Learned Q-table ===")
for i, q in enumerate(q_table):
    print(f"Position {i}: Left={q[0]:.2f}, Right={q[1]:.2f}")
# %%
