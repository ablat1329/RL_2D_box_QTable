# %%
import numpy as np
import random
import os
import time

# === GRID SETUP ===
GRID_SIZE = 8
ACTIONS = ['UP', 'DOWN', 'LEFT', 'RIGHT']
goal = (0, 7)
start = (7, 0)
obstacles = {(1,2),(2,3),(5,5),(6,1)}  # example obstacles

# === REWARDS ===
REWARD_STEP = -1
REWARD_GOAL = 20
REWARD_OBSTACLE = -10

# === Q-LEARNING PARAMETERS ===
alpha = 0.1
gamma = 0.9
epsilon = 0.1
EPISODES = 400

# === Q-TABLE INIT ===
Q = {}
for y in range(GRID_SIZE):
    for x in range(GRID_SIZE):
        Q[(y,x)] = np.zeros(len(ACTIONS))

# === ANSI COLORS ===
RESET = "\033[0m"
RED = "\033[31m"
YELLOW = "\033[33m"
GREEN = "\033[32m"

def color_for_q(q):
    if q >= 10: return GREEN
    elif q >= 0: return YELLOW
    else: return RED

# === ENVIRONMENT LOGIC ===
def step(state, action):
    y, x = state
    if action=='UP': y-=1
    if action=='DOWN': y+=1
    if action=='LEFT': x-=1
    if action=='RIGHT': x+=1
    new_y = max(0, min(GRID_SIZE-1, y))
    new_x = max(0, min(GRID_SIZE-1, x))
    new_state = (new_y,new_x)

    if new_state in obstacles:
        return state, REWARD_OBSTACLE, True
    elif new_state == goal:
        return new_state, REWARD_GOAL, True
    else:
        return new_state, REWARD_STEP, False

def choose_action(state):
    if random.random() < epsilon:
        return random.choice(ACTIONS)
    else:
        return ACTIONS[np.argmax(Q[state])]

# === DISPLAY FUNCTION ===
def print_dashboard(agent_pos, visited=set()):
    os.system('cls' if os.name=='nt' else 'clear')
    arrows = ['↑','↓','←','→']
    print(" RL AGENT DASHBOARD ".center(80,"="))

    # Compute cumulative heatmap values
    heatmap_vals = np.zeros((GRID_SIZE, GRID_SIZE))
    for y in range(GRID_SIZE):
        for x in range(GRID_SIZE):
            if (y,x) in obstacles:
                heatmap_vals[y,x] = np.nan
            elif (y,x) == goal:
                heatmap_vals[y,x] = REWARD_GOAL
            else:
                heatmap_vals[y,x] = np.max(Q[(y,x)])

    # Display grid + Q-table + mini heatmap
    for y in range(GRID_SIZE):
        row_grid = ""
        row_q = ""
        row_heat = ""
        for x in range(GRID_SIZE):
            # Grid display
            if (y,x)==goal:
                row_grid += "⚡ "
            elif (y,x) in obstacles:
                row_grid += "🟥 "
            elif (y,x)==agent_pos:
                row_grid += "🟩 "
            elif (y,x) in visited:
                row_grid += "⬛ "
            else:
                row_grid += "⬜ "

            # Q-table arrow + value
            if (y,x) in obstacles:
                row_q += "--█-- "
            elif (y,x)==goal:
                row_q += " ⚡20"
            else:
                best_idx = np.argmax(Q[(y,x)])
                q_val = Q[(y,x)][best_idx]
                c = color_for_q(q_val)
                row_q += f"{c}{arrows[best_idx]}{q_val:4.1f}{RESET} "

            # Mini heatmap
            val = heatmap_vals[y,x]
            if np.isnan(val):
                row_heat += "▓ "
            elif val >= 10:
                row_heat += GREEN + "■ " + RESET
            elif val >= 0:
                row_heat += YELLOW + "■ " + RESET
            else:
                row_heat += RED + "■ " + RESET

        print(f"{row_grid}   {row_q}   {row_heat}")
    print("="*80 + "\n")

# === TRAINING LOOP ===
for episode in range(EPISODES):
    state = start
    done = False
    visited = set()
    steps = 0
    total_reward = 0

    while not done and steps < 150:

        # print_dashboard(state, visited)
        # print(f"Episode {episode+1}/{EPISODES} | Step: {steps} | Total Reward: {total_reward}")
        # time.sleep(0.1)
        if episode % 10 == 0:  # visualize every 10th episode
            print_dashboard(state, visited)
            print(f"Episode {episode+1}/{EPISODES} | Step: {steps} | Total Reward: {total_reward}")
            time.sleep(0.1)

        action = choose_action(state)
        next_state, reward, done = step(state, action)

        # Q-learning update
        old_val = Q[state][ACTIONS.index(action)]
        next_max = np.max(Q[next_state])
        Q[state][ACTIONS.index(action)] = old_val + alpha * (reward + gamma*next_max - old_val)

        visited.add(state)
        state = next_state
        total_reward += reward
        steps += 1
    if episode % 10 == 0:
        print_dashboard(state, visited)
        print(f"✅ Episode {episode+1} finished in {steps} steps with total reward {total_reward}")
        time.sleep(0.5)

    # print_dashboard(state, visited)
    # print(f"✅ Episode {episode+1} finished in {steps} steps with total reward {total_reward}")
    # time.sleep(0.5)


# %%
# === FINAL POLICY SUMMARY ===
current = start
path = [current]
visited_path = set()
max_steps = GRID_SIZE*GRID_SIZE

while current != goal and len(path) < max_steps:
    best_idx = np.argmax(Q[current])
    action = ACTIONS[best_idx]
    y, x = current
    if action=='UP': y-=1
    if action=='DOWN': y+=1
    if action=='LEFT': x-=1
    if action=='RIGHT': x+=1
    y = max(0,min(GRID_SIZE-1,y))
    x = max(0,min(GRID_SIZE-1,x))
    next_state = (y,x)
    if next_state in visited_path or next_state in obstacles:
        break
    path.append(next_state)
    visited_path.add(current)
    current = next_state

# Display final policy
print("\nFINAL POLICY SUMMARY\n")
for y in range(GRID_SIZE):
    row_grid = ""
    row_heat = ""
    for x in range(GRID_SIZE):
        if (y,x) == start:
            row_grid += "🟩 "
        elif (y,x) == goal:
            row_grid += "⚡ "
        elif (y,x) in obstacles:
            row_grid += "🟥 "
        elif (y,x) in path:
            row_grid += "🟪 "
        else:
            row_grid += "⬜ "

        # heatmap color
        val = np.max(Q[(y,x)]) if (y,x) not in obstacles else np.nan
        if np.isnan(val):
            row_heat += "▓ "
        elif val >= 10:
            row_heat += GREEN + "■ " + RESET
        elif val >= 0:
            row_heat += YELLOW + "■ " + RESET
        else:
            row_heat += RED + "■ " + RESET
    print(f"{row_grid}   {row_heat}")

print("\nLegend: 🟩 Start | ⚡ Goal | 🟥 Obstacles | 🟪 Optimal Path | ■ Heatmap Max-Q")



# Single-width symbols
OBSTACLE = '▓'
GOAL = 'G'
ARROWS = ['↑','↓','←','→']

print("\nFINAL LEARNED POLICY (Arrows)\n")
for y in range(GRID_SIZE):
    row = ""
    for x in range(GRID_SIZE):
        state = (y,x)
        if state in obstacles:
            row += OBSTACLE + ' '
        elif state == goal:
            row += GOAL + ' '
        else:
            best_idx = np.argmax(Q[state])
            row += ARROWS[best_idx] + ' '
    print(row)

print("\nLegend: ↑ Up | ↓ Down | ← Left | → Right | ▓ Obstacle | G Goal")
