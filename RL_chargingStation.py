# %%
import numpy as np
import random
import time
import os
import matplotlib.pyplot as plt

# === WORLD SETUP ===
GRID_SIZE = 5
ACTIONS = ['UP', 'DOWN', 'LEFT', 'RIGHT']
goal = (0, 4)
obstacles = {(1, 1), (1, 2), (2, 3), (3, 1)}
start = (4, 0)

# === REWARDS ===
REWARD_STEP = -1
REWARD_GOAL = 20
REWARD_OBSTACLE = -10

# === LEARNING PARAMETERS ===
alpha = 0.1      # learning rate
gamma = 0.9      # discount factor
epsilon = 0.1    # exploration rate
EPISODES = 200   # total episodes

# === Q-TABLE INITIALIZATION ===
Q = {}
for y in range(GRID_SIZE):
    for x in range(GRID_SIZE):
        Q[(y, x)] = np.zeros(len(ACTIONS))

# === ENVIRONMENT LOGIC ===
def step(state, action):
    y, x = state
    if action == 'UP': y -= 1
    if action == 'DOWN': y += 1
    if action == 'LEFT': x -= 1
    if action == 'RIGHT': x += 1

    new_y = max(0, min(GRID_SIZE - 1, y))
    new_x = max(0, min(GRID_SIZE - 1, x))
    new_state = (new_y, new_x)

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

# === DISPLAY FUNCTIONS ===
def print_world(agent_pos, visited=set()):
    os.system('cls' if os.name == 'nt' else 'clear')
    print("\n" + " RL Agent World ".center(25, "="))
    for y in range(GRID_SIZE):
        row = ""
        for x in range(GRID_SIZE):
            if (y, x) == goal:
                row += "⚡ "
            elif (y, x) in obstacles:
                row += "🟥 "
            elif (y, x) == agent_pos:
                row += "🟩 "
            elif (y, x) in visited:
                row += "⬛ "
            else:
                row += "⬜ "
        print(row)
    print("="*25 + "\n")

def print_policy():
    arrows = {'UP': '↑', 'DOWN': '↓', 'LEFT': '←', 'RIGHT': '→'}
    print("Learned Policy:")
    for y in range(GRID_SIZE):
        row = ""
        for x in range(GRID_SIZE):
            if (y, x) == goal:
                row += "⚡ "
            elif (y, x) in obstacles:
                # row += "🟥 "
                row += "▓ "

            else:
                best_a = np.argmax(Q[(y, x)])
                row += arrows[ACTIONS[best_a]] + " "
        print(row)
    print()

# === TRAINING LOOP ===
episode_rewards = []

for episode in range(EPISODES):
    state = start
    done = False
    total_reward = 0
    visited = set()
    steps = 0

    while not done and steps < 50:
        if episode % 10 == 0:  # visualize every 10th episode
            print_world(state, visited)
            print(f"Episode: {episode+1}/{EPISODES} | Step: {steps} | Reward: {total_reward}")
            time.sleep(0.1)

        action = choose_action(state)
        next_state, reward, done = step(state, action)

        old_value = Q[state][ACTIONS.index(action)]
        next_max = np.max(Q[next_state])
        new_value = old_value + alpha * (reward + gamma * next_max - old_value)
        Q[state][ACTIONS.index(action)] = new_value

        visited.add(state)
        state = next_state
        total_reward += reward
        steps += 1

    episode_rewards.append(total_reward)
    if episode % 10 == 0:
        print_world(state, visited)
        print(f"✅ Episode {episode+1} finished in {steps} steps with total reward {total_reward}")
        print_policy()
        time.sleep(0.5)

# === AFTER TRAINING ===
plt.figure(figsize=(8,4))
plt.plot(episode_rewards)
plt.title("Learning Progress (Total Reward per Episode)")
plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.grid(True)
plt.show()

# %%
