import numpy as np
import random
import os
import time
import sys
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# === GRID SETUP ===
GRID_SIZE = 10
ACTIONS = ["UP", "DOWN", "LEFT", "RIGHT"]
start, goal = (7, 0), (0, 7)
# moving_obstacles = set()
# while len(moving_obstacles) < 4:
#     pos = (random.randint(0, GRID_SIZE - 1), random.randint(0, GRID_SIZE - 1))
#     if pos != goal:
#         moving_obstacles.add(pos)
# moving_obstacles = list(moving_obstacles)
moving_obstacles = [(1, 2), (2, 3), (5, 5), (6, 1)]

# === REWARDS ===
REWARD_STEP = -1
REWARD_GOAL = 20
REWARD_OBSTACLE = -10
REWARD_RISK = -5
REWARD_WALL = -3

# === Q-LEARNING PARAMETERS ===
alpha, gamma, epsilon = 0.1, 0.9, 0.2
EPISODES = 6000

# === Q-TABLE ===
Q = {}
def get_state(agent_pos, obstacles_set):
    y, x = agent_pos
    obs_up = int((y - 1, x) in obstacles_set or y == 0)
    obs_down = int((y + 1, x) in obstacles_set or y == GRID_SIZE - 1)
    obs_left = int((y, x - 1) in obstacles_set or x == 0)
    obs_right = int((y, x + 1) in obstacles_set or x == GRID_SIZE - 1)
    return (y, x, obs_up, obs_down, obs_left, obs_right)

for y in range(GRID_SIZE):
    for x in range(GRID_SIZE):
        for up in [0, 1]:
            for down in [0, 1]:
                for left in [0, 1]:
                    for right in [0, 1]:
                        Q[(y, x, up, down, left, right)] = np.zeros(len(ACTIONS))

# === MOVE OBSTACLES (non-overlapping) ===
def move_obstacles(obstacles_set):
    new_pos = set()
    for y, x in random.sample(list(obstacles_set), len(obstacles_set)):
        dy, dx = random.choice([(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)])
        ny, nx = max(0, min(GRID_SIZE - 1, y + dy)), max(0, min(GRID_SIZE - 1, x + dx))
        if (ny, nx) in new_pos or (ny, nx) in {goal}:
            new_pos.add((y, x))
        else:
            new_pos.add((ny, nx))
    return new_pos
# If the obstacle tries to move into a cell that’s already in new_pos, you keep the old position (y, x).
# But if two obstacles try to swap positions or if multiple move to the same cell, you effectively overwrite some positions, because new_pos is a set — duplicate positions are automatically removed.
# Also, the goal is protected, but there’s no protection for overlapping obstacles, so random moves can make obstacles collapse into fewer positions.

def move_obstacles_random(obstacles_set):
    new_pos = set()
    original_positions = list(obstacles_set)
    random.shuffle(original_positions)

    for y, x in original_positions:
        # try 10 times to move to a free position
        for _ in range(10):
            dy, dx = random.choice([(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)])
            ny, nx = max(0, min(GRID_SIZE - 1, y + dy)), max(0, min(GRID_SIZE - 1, x + dx))
            if (ny, nx) not in new_pos and (ny, nx) != goal:
                new_pos.add((ny, nx))
                break
        else:
            # if cannot move after 10 tries, stay
            new_pos.add((y, x))
    return new_pos

# === GET RISKY CELLS ===
def get_risky_cells(obstacles_set):
    return {
        (y + dy, x + dx)
        for y, x in obstacles_set
        for dy, dx in [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]
        if 0 <= y + dy < GRID_SIZE
        and 0 <= x + dx < GRID_SIZE
        and (y + dy, x + dx) not in obstacles_set
        and (y + dy, x + dx) != goal
    }

# === STEP FUNCTION ===
def step(state, action, obstacles_set):
    y, x = state
    if action == "UP": y -= 1
    elif action == "DOWN": y += 1
    elif action == "LEFT": x -= 1
    elif action == "RIGHT": x += 1
    clamped_y, clamped_x = max(0, min(GRID_SIZE - 1, y)), max(0, min(GRID_SIZE - 1, x))
    hit_wall = (clamped_y != y) or (clamped_x != x)
    next_state = (clamped_y, clamped_x)

    new_obstacles = move_obstacles(obstacles_set)
    risky_cells = get_risky_cells(new_obstacles)

    if next_state in new_obstacles:
        reward, done = REWARD_OBSTACLE, True
    elif next_state in risky_cells:
        reward, done = REWARD_RISK, False
    elif next_state == goal:
        reward, done = REWARD_GOAL, True
    elif hit_wall:
        reward, done = REWARD_STEP + REWARD_WALL, False
    else:
        reward, done = REWARD_STEP, False

    return next_state, reward, done, new_obstacles, risky_cells

# === CHOOSE ACTION ===
def choose_action(state_key, agent_pos, obstacles_set, risky_cells, epsilon):
    def next_pos(a):
        dy = -1 if a == "UP" else 1 if a == "DOWN" else 0
        dx = -1 if a == "LEFT" else 1 if a == "RIGHT" else 0
        ny = max(0, min(GRID_SIZE - 1, agent_pos[0] + dy))
        nx = max(0, min(GRID_SIZE - 1, agent_pos[1] + dx))
        return ny, nx

    if random.random() < epsilon:
        safe = [a for a in ACTIONS if next_pos(a) not in obstacles_set and next_pos(a) not in risky_cells]
        return random.choice(safe) if safe else random.choice(ACTIONS)

    q_vals = Q[state_key].copy()
    for i, a in enumerate(ACTIONS):
        ny, nx = next_pos(a)
        if (ny, nx) in obstacles_set or (ny, nx) in risky_cells:
            q_vals[i] = -np.inf
    return ACTIONS[np.argmax(q_vals)]

# === TRAINING LOOP (Randomized Start Each Episode) ===
# === TRAINING LOOP (Random Start + Smoothed Performance Tracking) ===
def moving_average(data, window=20):
    if len(data) < window:
        return data
    return np.convolve(data, np.ones(window)/window, mode='valid')

episode_rewards, episode_steps = [], []

for episode in range(EPISODES):
    possible_starts = [
        (y, x)
        for y in range(GRID_SIZE)
        for x in range(GRID_SIZE)
        if (y, x) != goal and (y, x) not in moving_obstacles
    ]
    state = random.choice(possible_starts)
    obstacles_set = set(moving_obstacles)
    done = False
    steps, total_reward = 0, 0

    # if episode % 50 == 0 or episode == EPISODES - 1:
    #     print(f"Episode {episode+1}/{EPISODES} — Random Start: {state}")

    while not done and steps < 150:
        risky_cells = get_risky_cells(obstacles_set)
        state_key = get_state(state, obstacles_set)
        action = choose_action(state_key, state, obstacles_set, risky_cells, epsilon)

        next_state, reward, done, obstacles_set, _ = step(state, action, obstacles_set)
        next_key = get_state(next_state, obstacles_set)

        Q[state_key][ACTIONS.index(action)] += alpha * (
            reward + gamma * np.max(Q[next_key]) - Q[state_key][ACTIONS.index(action)]
        )

        state = next_state
        total_reward += reward
        steps += 1

    episode_rewards.append(total_reward)
    episode_steps.append(steps)
    epsilon = max(0.05, epsilon * 0.995)

# === TRAINING PERFORMANCE PLOT ===
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(episode_rewards, color="purple", alpha=0.4, label="Raw")
plt.plot(moving_average(episode_rewards, 20), color="purple", linewidth=2, label="Smoothed")
plt.title("Episode Rewards Over Time")
plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(episode_steps, color="orange", alpha=0.4, label="Raw")
plt.plot(moving_average(episode_steps, 20), color="orange", linewidth=2, label="Smoothed")
plt.title("Steps per Episode")
plt.xlabel("Episode")
plt.ylabel("Steps Taken")
plt.legend()

plt.tight_layout()
plt.show()

# === DASHBOARD & LIVE RUN (Randomized Start) ===
ARROWS = ["↑", "↓", "←", "→"]
OBSTACLE, GOAL, AGENT, RISKY, TRAIL = "▓", "⚡", "■", "x", "○"
# OBSTACLE, GOAL, AGENT, RISKY, TRAIL = "▓", "●", "■", "x", "○"
RESET, RED, GREEN = "\033[0m", "\033[31m", "\033[32m"

# Random start for testing too
possible_starts = [
    (y, x)
    for y in range(GRID_SIZE)
    for x in range(GRID_SIZE)
    if (y, x) != goal and (y, x) not in moving_obstacles
]
state = random.choice(possible_starts)
# state = start
start_state = state
obstacles_set = set(moving_obstacles)
visited = set()
max_steps = 50
step_count = 0

print(f"Live Dashboard — Start Pos. : {start_state}")
# === POLICY & HEATMAP VISUALIZATION ===
print("\n=== Learned Policy Map ===")
for y in range(GRID_SIZE):
    row = ""
    for x in range(GRID_SIZE):
        s_key = get_state((y, x), set())
        # print(s_key, Q[s_key])

        if (y, x) == goal:
            row += "⚡ "
        # elif (y, x) in moving_obstacles:
        #     row += "▓ "
        else:
            row += ARROWS[np.argmax(Q[s_key])] + " "
    print(row)
def clear_screen():
    if "ipykernel" in sys.modules:
        from IPython.display import clear_output
        clear_output(wait=True)
    else:
        os.system("cls" if os.name == "nt" else "clear")

while not (state == goal) and max_steps > 0:
    # clear_screen()
    risky_cells = get_risky_cells(obstacles_set)
    state_key = get_state(state, obstacles_set)
    action = choose_action(state_key, state, obstacles_set, risky_cells, epsilon=0)

    state, reward, done, obstacles_set, risky_cells = step(state, action, obstacles_set)
    visited.add(state)
    max_steps -= 1
    step_count += 1

    print("Legend: 🟩 Agent | ⚡ Goal | ▓ Obstacle | x Risk zone | ○ Trail | Arrows = policy\n")
    for y in range(GRID_SIZE):
        row = ""
        for x in range(GRID_SIZE):
            pos = (y, x)
            s_key = get_state(pos, obstacles_set)
            if pos == state:
                row += AGENT + " "
            elif pos == goal:
                row += GOAL + " "
            elif pos in obstacles_set:
                row += OBSTACLE + " "
            elif pos in risky_cells:
                row += RED + RISKY + RESET + " "
            elif pos in visited:
                row += GREEN + TRAIL + RESET + " "
            else:
                row += ARROWS[np.argmax(Q[s_key])] + " "
        print(row)
    print(f"\nStep: {step_count} | Visited: {len(visited)} | Agent: {state} | Reward: {reward}")
    time.sleep(0.4)

# %%
# === POLICY & HEATMAP VISUALIZATION ===
print("\n=== Learned Policy Map ===")
for y in range(GRID_SIZE):
    row = ""
    for x in range(GRID_SIZE):
        s_key = get_state((y, x), set())
        # print(s_key, Q[s_key])

        if (y, x) == goal:
            row += "⚡ "
        # elif (y, x) in moving_obstacles:
        #     row += "▓ "
        else:
            row += ARROWS[np.argmax(Q[s_key])] + " "
    print(row)

# %%
values = np.zeros((GRID_SIZE, GRID_SIZE))
for y in range(GRID_SIZE):
    for x in range(GRID_SIZE):
        s_key = get_state((y, x), set())
        values[y, x] = np.max(Q[s_key])

plt.imshow(values, cmap="plasma", origin="upper")
plt.colorbar(label="Max Q-Value")
plt.scatter([goal[1]], [goal[0]], marker="*", c="yellow", s=180, label="Goal")
plt.title("Learned State Values")
plt.legend(loc="upper left")
plt.show()


# === FINAL VISUALIZATION WITHOUT OBSTACLES ===
fig, axes = plt.subplots(1, 2, figsize=(12, 6))
print(f"Live Dashboard — Start Pos. : {start_state}")

# Left: With Obstacles
ax = axes[0]
ax.set_title("Learned Policy Map (with Obstacles)")
ax.set_xticks([]); ax.set_yticks([])
for y in range(GRID_SIZE):
    for x in range(GRID_SIZE):
        s_key = get_state((y, x), set())
        if (y, x) == goal: text = "⚡"
        elif (y, x) in moving_obstacles: text = "▓"
        else: text = ARROWS[np.argmax(Q[s_key])]
        ax.text(x, y, text, ha="center", va="center", fontsize=16)

# Superimpose circle on start position
start_x, start_y = start_state[1], start_state[0]
circle = patches.Circle((start_x, start_y), 0.3, fill=False, edgecolor='blue', linewidth=2)
ax.add_patch(circle)

ax.set_xlim(-0.5, GRID_SIZE-0.5); ax.set_ylim(GRID_SIZE-0.5, -0.5)

# Right: No Obstacles (Visited Path)
ax = axes[1]
ax.set_title("Learned Policy & Visited Path (No Obstacles)")
ax.set_xticks([]); ax.set_yticks([])
for y in range(GRID_SIZE):
    for x in range(GRID_SIZE):
        pos = (y, x)
        s_key = get_state(pos, set())  # no obstacles
        if pos == goal:
            ax.text(x, y, "⚡", ha="center", va="center", fontsize=16)
        elif pos in visited:
            ax.scatter(x, y, s=200, facecolors="green", edgecolors="green", linewidths=2)
        # elif pos == start_state:
        #     ax.text(x, y, "■", ha="center", va="center", fontsize=10)
        else:
            ax.text(x, y, ARROWS[np.argmax(Q[s_key])], ha="center", va="center", fontsize=16)

# Superimpose circle on start position
start_x, start_y = start_state[1], start_state[0]
circle = patches.Circle((start_x, start_y), 0.3, fill=False, edgecolor='blue', linewidth=2)
ax.add_patch(circle)

ax.set_xlim(-0.5, GRID_SIZE-0.5); ax.set_ylim(GRID_SIZE-0.5, -0.5)
plt.tight_layout()
plt.show()

# === FINAL SIDE-BY-SIDE VISUALIZATION ===
fig, axes = plt.subplots(1, 2, figsize=(12, 6))

# --- Left: Learned Policy Map (using max Q-value per cell) ---
ax = axes[0]
ax.set_title("Learned Policy Map (best Q per cell)")
ax.set_xticks([])
ax.set_yticks([])

for y in range(GRID_SIZE):
    for x in range(GRID_SIZE):
        # pick the Q-table entry with highest max value for this position
        cell_keys = [k for k in Q.keys() if k[0] == y and k[1] == x]
        best_key = max(cell_keys, key=lambda k: np.max(Q[k]))
        if (y, x) == goal:
            text = "⚡"
        # elif (y, x) == start_state:
        #     text = "■"
        else:
            text = ARROWS[np.argmax(Q[best_key])]
        ax.text(x, y, text, ha="center", va="center", fontsize=16)
# Superimpose circle on start position
start_x, start_y = start_state[1], start_state[0]
circle = patches.Circle((start_x, start_y), 0.3, fill=False, edgecolor='blue', linewidth=2)
ax.add_patch(circle)

ax.set_xlim(-0.5, GRID_SIZE-0.5)
ax.set_ylim(GRID_SIZE-0.5, -0.5)

# --- Right: Learned Policy & Visited Path (no obstacles, colored circles) ---
ax = axes[1]
ax.set_title("Visited Path & Policy")
ax.set_xticks([])
ax.set_yticks([])

for y in range(GRID_SIZE):
    for x in range(GRID_SIZE):
        pos = (y, x)
        # pick best Q-value for this position, ignoring obstacles
        cell_keys = [k for k in Q.keys() if k[0] == y and k[1] == x]
        best_key = max(cell_keys, key=lambda k: np.max(Q[k]))

        if pos == goal:
            ax.text(x, y, "⚡", ha="center", va="center", fontsize=16)
        elif pos == start_state:
            ax.text(x, y, "■", ha="center", va="center", fontsize=16)
        elif pos in visited:
            ax.scatter(x, y, s=200, facecolors="green", edgecolors="green", linewidths=2)  # hollow green circle
        else:
            ax.text(x, y, ARROWS[np.argmax(Q[best_key])], ha="center", va="center", fontsize=16)
# Superimpose circle on start position
start_x, start_y = start_state[1], start_state[0]
circle = patches.Circle((start_x, start_y), 0.3, fill=False, edgecolor='blue', linewidth=2)
ax.add_patch(circle)

ax.set_xlim(-0.5, GRID_SIZE-0.5)
ax.set_ylim(GRID_SIZE-0.5, -0.5)

plt.tight_layout()
plt.show()


# %%
# import itertools
# import matplotlib.pyplot as plt

# pos = (7, 0)
# neighbors = ["UP", "DOWN", "LEFT", "RIGHT"]
# colors = {"UP":"skyblue", "DOWN":"orange", "LEFT":"green", "RIGHT":"red"}

# # Generate all 16 neighbor obstacle configurations
# configs = list(itertools.product([0,1], repeat=4))

# best_actions = []
# best_qs = []
# risky_flags = []

# print(f"Q-values for agent at {pos} with neighbor obstacles:\n")
# for config in configs:
#     key = pos + config
#     q_vals = Q[key]
#     best_idx = np.argmax(q_vals)
#     best_actions.append(neighbors[best_idx])
#     best_qs.append(q_vals[best_idx])

#     # Risky directions are those where neighbor is 1 (obstacle present or may appear)
#     risky = config  # config = (obs_up, obs_down, obs_left, obs_right)
#     risky_flags.append(risky)

#     print(f"Up:{config[0]} Down:{config[1]} Left:{config[2]} Right:{config[3]} -> Best: {neighbors[best_idx]}, Q={q_vals[best_idx]:.2f}")

# # --- Plot the Q-values with color-coded actions and risky overlay ---
# fig, ax = plt.subplots(figsize=(12,5))
# bar_width = 0.6

# for i, (q, act, risk) in enumerate(zip(best_qs, best_actions, risky_flags)):
#     bar_color = colors[act]
#     # If the best action is risky, add a hatch pattern
#     hatch = "///" if risk[neighbors.index(act)] else ""
#     ax.bar(i, q, color=bar_color, hatch=hatch, width=bar_width)

# ax.set_xticks(range(len(configs)))
# ax.set_xticklabels([f"{c}" for c in configs], rotation=45, ha="right")
# ax.set_ylabel("Best Q-value")
# ax.set_title(f"Best Q-values and preferred actions at {pos} (risky moves hatched)")

# # Create a legend for the colors
# for action, color in colors.items():
#     ax.bar(0, 0, color=color, label=action)
# ax.legend(title="Action")

# plt.tight_layout()
# plt.show()

# import itertools
# import matplotlib.pyplot as plt

# # pos = (5, 0)
# neighbors = ["UP", "DOWN", "LEFT", "RIGHT"]
# colors = {"UP": "skyblue", "DOWN": "orange", "LEFT": "green", "RIGHT": "red"}

# # All 16 possible obstacle configurations around the agent
# configs = list(itertools.product([0, 1], repeat=4))

# fig, ax = plt.subplots(figsize=(14, 6))
# bar_width = 0.18

# for i, config in enumerate(configs):
#     key = pos + config
#     q_vals = Q[key]

#     # Plot all four actions
#     for j, action in enumerate(neighbors):
#         hatch = "///" if config[j] == 1 else ""  # hatch if risky
#         ax.bar(i + j*bar_width, q_vals[j], width=bar_width, color=colors[action], hatch=hatch)

# # X-axis labels as configurations
# ax.set_xticks([i + 1.5*bar_width for i in range(len(configs))])
# ax.set_xticklabels([str(c) for c in configs], rotation=45, ha="right")
# ax.set_ylabel("Q-value")
# ax.set_title(f"All Q-values and risky moves at {pos} (hatch = risky)")

# # Legend for directions
# for action, color in colors.items():
#     ax.bar(0, 0, color=color, label=action)
# ax.legend(title="Action")

# plt.tight_layout()
# plt.show()

# %% Just for fun, show the symbols in a grid and aligned
# pip install wcwidth
from wcwidth import wcswidth

def pad_symbol(sym, cell_width=2):
    """Pad any symbol to fixed visible width (for terminals/Jupyter)."""
    width = wcswidth(sym)
    if width < 0:
        width = len(sym)
    padding = " " * max(cell_width - width, 0)
    return sym + padding

# Define your legend
symbols = {
    "agent": "🟩",
    "goal": "⚡",
    "obstacle": "▓",
    "risk": "x",
    "trail": "○",
    "arrow_up": "↑",
    "arrow_down": "↓",
    "arrow_left": "←",
    "arrow_right": "→"
}

# Example grid (list of list of symbols)
grid = [
    ["x", "→", "→", "x", "→", "→", "→", "⚡", "←", "←"],
    ["▓", "x", "x", "▓", "x", "→", "→", "🟩", "↑", "←"],
    ["x", "→", "→", "x", "→", "↑", "→", "○ ", "↑", "←"],
    ["x", "→", "→", "x", "→", "↑", "→", "○ ", "↑", "←"],
    ["x", "→", "→", "x", "→", "↑", "→", "🟩", "↑", "←"],
    ["x", "→", "→", "x", "→", "↑", "→", "○ ", "↑", "←"],
    ["x", "→", "→", "x", "→", "↑", "→", "○ ", "↑", "←"],
    ["x", "→", "→", "x", "→", "→", "→", "⚡", "←", "←"],
]

# Render grid
cell_w = 2  # tweak if spacing looks tight or wide in your font
for row in grid:
    line = "".join(pad_symbol(cell, cell_w) for cell in row)
    print(line)


