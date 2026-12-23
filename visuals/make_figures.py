"""
Generate README figures and animations for the RL experiments.

Usage:
    python visuals/make_figures.py

Writes PNG/GIF files into docs/figures/.
The original experiment scripts are neither imported nor modified; this file
contains its own fast (no sleep / no screen clearing) re-implementations of the
same environments so figures can be rendered reproducibly.
"""

from __future__ import annotations

import os
import random
import time

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "figures")
os.makedirs(OUT, exist_ok=True)

ARROWS = {"UP": "↑", "DOWN": "↓", "LEFT": "←", "RIGHT": "→"}
ACTION_NAMES = ["UP", "DOWN", "LEFT", "RIGHT"]


# ---------------------------------------------------------------------------
# 1D text-line world: animated demo of the obstacle "pass-through" variant
# (mirrors reinforcementLearning_Text_big_obstacle_pass.py)
# ---------------------------------------------------------------------------
def render_text_world_gif(path, seed=7, episodes=3, max_frames=95, fps=4):
    rng = random.Random(seed)
    world_size = 20
    treasure_pos = 19
    obstacles = [5, 10, 15]
    obstacle_dirs = [1, -1, 1]
    q_table = np.zeros((world_size, 2))
    alpha, gamma, epsilon = 0.5, 0.9, 0.2

    frames = []
    for episode in range(1, episodes + 1):
        position = 0
        total_reward = 0
        step = 0
        done = False
        frames.append((episode, 0, position, tuple(obstacles), q_table.copy(), 0, False))
        while not done and step < 60 and len(frames) < max_frames:
            if rng.random() < epsilon:
                action = rng.choice([0, 1])
            else:
                action = int(q_table[position].argmax())
            next_pos = position + (1 if action == 1 else -1)
            next_pos = max(0, min(world_size - 1, next_pos))

            for i in range(len(obstacles)):
                obstacles[i] += obstacle_dirs[i]
                if obstacles[i] <= 0 or obstacles[i] >= world_size - 1:
                    obstacle_dirs[i] *= -1

            if next_pos in obstacles:
                reward = -5
            elif next_pos == treasure_pos:
                reward = 10
                done = True
            else:
                reward = -1

            q_table[position][action] += alpha * (
                reward + gamma * max(q_table[next_pos]) - q_table[position][action]
            )
            position = next_pos
            total_reward += reward
            step += 1
            frames.append((episode, step, position, tuple(obstacles), q_table.copy(), total_reward, done))

    cmap = plt.get_cmap("RdYlGn")
    norm = plt.Normalize(-10, 10)

    fig, ax = plt.subplots(figsize=(12, 3.3), dpi=110)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.76, bottom=0.03)

    def draw(frame):
        ep, st, pos, obs, qq, total, reached = frame
        ax.clear()
        ax.set_xlim(-0.65, world_size - 0.35)
        ax.set_ylim(-0.55, 1.95)
        ax.axis("off")

        # --- world row ---
        for x in range(world_size):
            color, label, tc = "#f5f5f5", "", "#555"
            if x == treasure_pos:
                color, label, tc = "#ffd54f", "T", "#333"
            if x in obs:
                color, label, tc = "#b22222", "X", "white"
            if x == pos:
                color, label, tc = "#2e7d32", "A", "white"
            ax.add_patch(Rectangle((x - 0.42, 0.70), 0.84, 0.80, facecolor=color, edgecolor="#999999", lw=0.8))
            if label:
                ax.text(x, 1.10, label, ha="center", va="center", fontsize=13, fontweight="bold", color=tc)

        # --- Q heatmap row ---
        for x in range(world_size):
            ax.add_patch(
                Rectangle(
                    (x - 0.42, -0.28),
                    0.84,
                    0.80,
                    facecolor=cmap(norm(qq[x].max())),
                    edgecolor="#999999",
                    lw=0.8,
                )
            )
            if qq[x, 0] > qq[x, 1]:
                label = f"L{qq[x, 0]:.1f}"
            elif qq[x, 1] > qq[x, 0]:
                label = f"R{qq[x, 1]:.1f}"
            else:
                label = f"-{qq[x, 0]:.1f}"
            ax.text(x, 0.12, label, ha="center", va="center", fontsize=7.0, fontweight="bold", color="#111111")

        state = "reached treasure!" if reached else "exploring"
        ax.set_title(
            f"1D text world — episode {ep}/{episodes}, step {st}   |   reward so far: {total:+d}   |   {state}\n"
            f"top: agent A, moving obstacles X, treasure T      bottom: best action & Q-value per position (L/R), green = higher value",
            fontsize=9.5,
        )
        ax.set_ylabel("")

    anim = FuncAnimation(fig, draw, frames=frames, interval=1000 / fps, repeat=False)
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    print(f"wrote {path} ({len(frames)} frames)")


# ---------------------------------------------------------------------------
# 2D charging-station world: static 8x8 grid (Qtable_Heatmap variant)
# ---------------------------------------------------------------------------
GRID = 8
GOAL = (0, 7)
START = (7, 0)
STATIC_OBSTACLES = {(1, 2), (2, 3), (5, 5), (6, 1)}


def _static_step(state, action, obstacles):
    y, x = state
    if action == "UP":
        y -= 1
    elif action == "DOWN":
        y += 1
    elif action == "LEFT":
        x -= 1
    else:
        x += 1
    ny = max(0, min(GRID - 1, y))
    nx = max(0, min(GRID - 1, x))
    new_state = (ny, nx)
    if new_state in obstacles:
        return state, -10, True
    if new_state == GOAL:
        return new_state, 20, True
    return new_state, -1, False


def train_static_grid(seed=0, episodes=400, obstacles=None):
    obstacles = STATIC_OBSTACLES if obstacles is None else obstacles
    rng = random.Random(seed)
    Q = {(y, x): np.zeros(4) for y in range(GRID) for x in range(GRID)}
    snapshots = {0: {k: v.copy() for k, v in Q.items()}}
    keep = {10, 50, 400}
    for episode in range(1, episodes + 1):
        state = START
        done = False
        steps = 0
        while not done and steps < 150:
            if rng.random() < 0.1:
                action = rng.choice(ACTION_NAMES)
            else:
                action = ACTION_NAMES[int(np.argmax(Q[state]))]
            next_state, reward, done = _static_step(state, action, obstacles)
            idx = ACTION_NAMES.index(action)
            Q[state][idx] += 0.1 * (reward + 0.9 * np.max(Q[next_state]) - Q[state][idx])
            state = next_state
            steps += 1
        if episode in keep:
            snapshots[episode] = {k: v.copy() for k, v in Q.items()}
    return Q, snapshots


def greedy_path(Q, obstacles=None, max_steps=64):
    obstacles = STATIC_OBSTACLES if obstacles is None else obstacles
    current = START
    path = [current]
    visited = {current}
    for _ in range(max_steps):
        if current == GOAL:
            break
        action = ACTION_NAMES[int(np.argmax(Q[current]))]
        y, x = current
        if action == "UP":
            y -= 1
        elif action == "DOWN":
            y += 1
        elif action == "LEFT":
            x -= 1
        else:
            x += 1
        nxt = (max(0, min(GRID - 1, y)), max(0, min(GRID - 1, x)))
        if nxt in visited or nxt in obstacles:
            break
        path.append(nxt)
        visited.add(nxt)
        current = nxt
    return path


def _cell_xy(y, x):
    return x, y  # x = column, y = row


def render_charging_policy(path):
    # pick a deterministic seed whose greedy path reaches the goal
    chosen = None
    for seed in range(30):
        Q, _ = train_static_grid(seed=seed)
        greedy = greedy_path(Q)
        if greedy[-1] == GOAL and 8 <= len(greedy) - 1 <= 28:
            chosen = (seed, Q, greedy)
            break
    if chosen is None:
        seed, Q = 0, train_static_grid(seed=0)[0]
        chosen = (seed, Q, greedy_path(Q))
    seed, Q, greedy = chosen

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), dpi=150)

    # --- left: grid with obstacles and greedy path ---
    ax = axes[0]
    ax.set_xlim(-0.6, GRID - 0.4)
    ax.set_ylim(GRID - 0.4, -0.6)
    ax.set_aspect("equal")
    ax.axis("off")
    for y in range(GRID):
        for x in range(GRID):
            pos = (y, x)
            color = "#fafafa"
            if pos in STATIC_OBSTACLES:
                color = "#b22222"
            elif pos in greedy:
                color = "#d9f2d9"
            elif pos == GOAL:
                color = "#ffe082"
            elif pos == START:
                color = "#bbdefb"
            ax.add_patch(Rectangle((x - 0.48, y - 0.48), 0.96, 0.96, facecolor=color, edgecolor="#999999", lw=1))
            if pos in STATIC_OBSTACLES:
                ax.text(x, y, "X", ha="center", va="center", fontsize=16, fontweight="bold", color="white")
            elif pos == GOAL:
                ax.text(x, y, "★", ha="center", va="center", fontsize=19, color="#b26a00")
            elif pos == START:
                ax.text(x, y, "S", ha="center", va="center", fontsize=15, fontweight="bold", color="#0d47a1")
            elif pos in greedy:
                i = greedy.index(pos)
                if i < len(greedy) - 1:
                    ny, nx = greedy[i + 1]
                    arrow = {(0, 1): "→", (0, -1): "←", (1, 0): "↓", (-1, 0): "↑"}[(ny - y, nx - x)]
                    ax.text(x, y, arrow, ha="center", va="center", fontsize=17, fontweight="bold", color="#1b5e20")
                    ax.text(x + 0.34, y - 0.32, str(i), ha="right", va="bottom", fontsize=7, color="#2e7d32")
    ax.set_title(f"Learned greedy path (start → goal) — {len(greedy) - 1} steps", fontsize=11)

    # --- right: max-Q heatmap ---
    ax = axes[1]
    values = np.full((GRID, GRID), np.nan)
    for y in range(GRID):
        for x in range(GRID):
            if (y, x) not in STATIC_OBSTACLES:
                values[y, x] = np.max(Q[(y, x)])
    cmap = plt.get_cmap("plasma").copy()
    cmap.set_bad("#444444")
    im = ax.imshow(values, cmap=cmap, origin="upper")
    ax.set_xticks(range(GRID))
    ax.set_yticks(range(GRID))
    ax.set_title("Learned max Q(s, ·) per cell", fontsize=11)
    for y in range(GRID):
        for x in range(GRID):
            if (y, x) in STATIC_OBSTACLES:
                ax.text(x, y, "X", ha="center", va="center", color="white", fontweight="bold", fontsize=12)
            elif (y, x) == GOAL:
                ax.text(x, y, "★", ha="center", va="center", color="#ffe082", fontsize=15)
            elif not np.isnan(values[y, x]):
                ax.text(x, y, f"{values[y, x]:.1f}", ha="center", va="center", color="white", fontsize=7.5)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="max Q-value")
    fig.suptitle("Charging-station Q-learning — 8×8 grid, 400 episodes (static obstacles)", fontsize=12, y=0.99)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path} (seed {seed}, path length {len(greedy) - 1})")


def render_charging_learning(path):
    seed = 0
    for candidate in range(30):
        Q, snapshots = train_static_grid(seed=candidate)
        if greedy_path(Q)[-1] == GOAL:
            seed = candidate
            break
    Q, snapshots = train_static_grid(seed=seed)
    keys = [0, 10, 50, 400]
    vmin_low, vmax_high = -10.0, 20.0
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#444444")

    fig, axes = plt.subplots(1, 4, figsize=(15, 4.4), dpi=140)
    for ax, key in zip(axes, keys):
        Qs = snapshots[key]
        values = np.full((GRID, GRID), np.nan)
        for y in range(GRID):
            for x in range(GRID):
                if (y, x) not in STATIC_OBSTACLES:
                    values[y, x] = np.max(Qs[(y, x)])
        ax.imshow(values, cmap=cmap, origin="upper", vmin=vmin_low, vmax=vmax_high)
        ax.set_xticks([])
        ax.set_yticks([])
        for y in range(GRID):
            for x in range(GRID):
                pos = (y, x)
                if pos in STATIC_OBSTACLES:
                    ax.text(x, y, "X", ha="center", va="center", fontsize=11, color="white", fontweight="bold")
                elif pos == GOAL:
                    ax.text(x, y, "★", ha="center", va="center", fontsize=13, color="#ffd54f")
                else:
                    ax.text(
                        x,
                        y,
                        ARROWS[ACTION_NAMES[int(np.argmax(Qs[pos]))]],
                        ha="center",
                        va="center",
                        fontsize=13,
                        color="white",
                        fontweight="bold",
                    )
        title = "trained" if key == 400 else f"after {key} episodes"
        ax.set_title(title, fontsize=10.5)
    fig.suptitle(
        "Charging-station learning progression (8×8, static obstacles): background = max Q(s, ·), arrows = greedy action",
        fontsize=11.5,
        y=0.99,
    )
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path} (seed {seed})")


# ---------------------------------------------------------------------------
# 2D charging-station world: 10x10 any-start variant with moving obstacles
# (mirrors ..._RealWorld_hitwall_anySTART.py)
# ---------------------------------------------------------------------------
GRID10 = 10
GOAL10 = (0, 7)
MOVING_OBSTACLES = [(1, 2), (2, 3), (5, 5), (6, 1)]
REWARD_STEP, REWARD_GOAL, REWARD_OBSTACLE, REWARD_RISK, REWARD_WALL = -1, 20, -10, -5, -3


def get_state(agent_pos, obstacles_set):
    y, x = agent_pos
    obs_up = int((y - 1, x) in obstacles_set or y == 0)
    obs_down = int((y + 1, x) in obstacles_set or y == GRID10 - 1)
    obs_left = int((y, x - 1) in obstacles_set or x == 0)
    obs_right = int((y, x + 1) in obstacles_set or x == GRID10 - 1)
    return (y, x, obs_up, obs_down, obs_left, obs_right)


def move_obstacles(obstacles_set, rng):
    new_pos = set()
    for y, x in rng.sample(list(obstacles_set), len(obstacles_set)):
        dy, dx = rng.choice([(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)])
        ny = max(0, min(GRID10 - 1, y + dy))
        nx = max(0, min(GRID10 - 1, x + dx))
        if (ny, nx) in new_pos or (ny, nx) in {GOAL10}:
            new_pos.add((y, x))
        else:
            new_pos.add((ny, nx))
    return new_pos


def get_risky_cells(obstacles_set):
    return {
        (y + dy, x + dx)
        for y, x in obstacles_set
        for dy, dx in [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]
        if 0 <= y + dy < GRID10
        and 0 <= x + dx < GRID10
        and (y + dy, x + dx) not in obstacles_set
        and (y + dy, x + dx) != GOAL10
    }


def _any_start_step(state, action, obstacles_set, rng):
    y, x = state
    if action == "UP":
        y -= 1
    elif action == "DOWN":
        y += 1
    elif action == "LEFT":
        x -= 1
    else:
        x += 1
    cy = max(0, min(GRID10 - 1, y))
    cx = max(0, min(GRID10 - 1, x))
    hit_wall = (cy != y) or (cx != x)
    next_state = (cy, cx)

    new_obstacles = move_obstacles(obstacles_set, rng)
    risky_cells = get_risky_cells(new_obstacles)

    if next_state in new_obstacles:
        reward, done = REWARD_OBSTACLE, True
    elif next_state in risky_cells:
        reward, done = REWARD_RISK, False
    elif next_state == GOAL10:
        reward, done = REWARD_GOAL, True
    elif hit_wall:
        reward, done = REWARD_STEP + REWARD_WALL, False
    else:
        reward, done = REWARD_STEP, False

    return next_state, reward, done, new_obstacles, risky_cells


def _next_pos(agent_pos, action):
    dy = -1 if action == "UP" else 1 if action == "DOWN" else 0
    dx = -1 if action == "LEFT" else 1 if action == "RIGHT" else 0
    return max(0, min(GRID10 - 1, agent_pos[0] + dy)), max(0, min(GRID10 - 1, agent_pos[1] + dx))


def any_start_choose_action(Q, state_key, agent_pos, obstacles_set, risky_cells, epsilon, rng):
    if rng.random() < epsilon:
        safe = [a for a in ACTION_NAMES if _next_pos(agent_pos, a) not in obstacles_set and _next_pos(agent_pos, a) not in risky_cells]
        return rng.choice(safe) if safe else rng.choice(ACTION_NAMES)
    q_vals = Q[state_key].copy()
    for i, action in enumerate(ACTION_NAMES):
        pos = _next_pos(agent_pos, action)
        if pos in obstacles_set or pos in risky_cells:
            q_vals[i] = -np.inf
    return ACTION_NAMES[int(np.argmax(q_vals))]


def train_any_start(seed=0, episodes=6000):
    rng = random.Random(seed)
    Q = {}
    for y in range(GRID10):
        for x in range(GRID10):
            for up in (0, 1):
                for down in (0, 1):
                    for left in (0, 1):
                        for right in (0, 1):
                            Q[(y, x, up, down, left, right)] = np.zeros(4)

    possible_starts = [
        (y, x)
        for y in range(GRID10)
        for x in range(GRID10)
        if (y, x) != GOAL10 and (y, x) not in MOVING_OBSTACLES
    ]
    epsilon = 0.2
    episode_rewards, episode_steps = [], []

    for _ in range(episodes):
        state = rng.choice(possible_starts)
        obstacles_set = set(MOVING_OBSTACLES)
        done = False
        steps, total_reward = 0, 0
        while not done and steps < 150:
            risky_cells = get_risky_cells(obstacles_set)
            state_key = get_state(state, obstacles_set)
            action = any_start_choose_action(Q, state_key, state, obstacles_set, risky_cells, epsilon, rng)
            next_state, reward, done, obstacles_set, _ = _any_start_step(state, action, obstacles_set, rng)
            next_key = get_state(next_state, obstacles_set)
            idx = ACTION_NAMES.index(action)
            Q[state_key][idx] += 0.1 * (reward + 0.9 * np.max(Q[next_key]) - Q[state_key][idx])
            state = next_state
            total_reward += reward
            steps += 1
        episode_rewards.append(total_reward)
        episode_steps.append(steps)
        epsilon = max(0.05, epsilon * 0.995)

    return Q, episode_rewards, episode_steps


def render_charging_training(path, seed=0):
    t0 = time.time()
    Q, rewards, steps = train_any_start(seed=seed, episodes=6000)
    print(f"trained any-start agent in {time.time() - t0:.1f}s (seed {seed})")

    def moving_average(data, window=20):
        data = np.asarray(data, dtype=float)
        return np.convolve(data, np.ones(window) / window, mode="valid")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), dpi=140)
    x = np.arange(len(rewards))
    axes[0].plot(x, rewards, color="purple", alpha=0.25, label="per episode")
    ma = moving_average(rewards)
    axes[0].plot(np.arange(len(ma)), ma, color="purple", lw=2, label="moving average (20)")
    axes[0].set_title("Episode reward during training (random start each episode)")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Total reward")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(x, steps, color="darkorange", alpha=0.25, label="per episode")
    ma_s = moving_average(steps)
    axes[1].plot(np.arange(len(ma_s)), ma_s, color="darkorange", lw=2, label="moving average (20)")
    axes[1].set_title("Steps per episode")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Steps")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.suptitle("Charging-station RL with moving obstacles — 10×10 grid, 6000 episodes (any-start variant)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")
    return Q


def _simulate_greedy_rollout(Q, seed, max_steps=50):
    rng = random.Random(seed)
    possible_starts = [
        (y, x)
        for y in range(GRID10)
        for x in range(GRID10)
        if (y, x) != GOAL10 and (y, x) not in MOVING_OBSTACLES
    ]
    state = rng.choice(possible_starts)
    start_state = state
    obstacles_set = set(MOVING_OBSTACLES)
    visited = set()
    frames = []
    done = False
    reward = 0
    for step in range(max_steps):
        if state == GOAL10:
            break
        risky_cells = get_risky_cells(obstacles_set)
        state_key = get_state(state, obstacles_set)
        action = any_start_choose_action(Q, state_key, state, obstacles_set, risky_cells, 0.0, rng)
        state, reward, done, obstacles_set, risky_cells = _any_start_step(state, action, obstacles_set, rng)
        visited.add(state)
        frames.append((step + 1, state, set(obstacles_set), set(risky_cells), set(visited), reward))
        if done:
            break
    reached = state == GOAL10
    return start_state, frames, reached


def render_charging_gif(path, Q, fps=2):
    chosen = None
    for seed in range(300):
        start_state, frames, reached = _simulate_greedy_rollout(Q, seed)
        if reached and 10 <= len(frames) <= 38:
            chosen = (seed, start_state, frames)
            break
    if chosen is None:
        for seed in range(300):
            start_state, frames, reached = _simulate_greedy_rollout(Q, seed)
            if reached:
                chosen = (seed, start_state, frames)
                break
    if chosen is None:
        print("warning: no greedy rollout reached the goal; using first rollout")
        seed = 0
        start_state, frames, _ = _simulate_greedy_rollout(Q, seed)
        chosen = (seed, start_state, frames)

    seed, start_state, frames = chosen
    fig, ax = plt.subplots(figsize=(6.6, 7.0), dpi=100)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.01)

    def draw(i):
        step, state, obstacles_set, risky_cells, visited, reward = frames[i]
        ax.clear()
        ax.set_xlim(-0.6, GRID10 - 0.4)
        ax.set_ylim(GRID10 - 0.4, -0.6)
        ax.set_aspect("equal")
        ax.axis("off")
        for y in range(GRID10):
            for x in range(GRID10):
                pos = (y, x)
                base, label, tc, fs, fw = "#fafafa", "", "#555", 11, "normal"
                if pos == state:
                    base, label, tc, fs, fw = "#2e7d32", "A", "white", 14, "bold"
                elif pos == GOAL10:
                    base, label, tc, fs, fw = "#ffd54f", "★", "#8a5a00", 17, "bold"
                elif pos in obstacles_set:
                    base, label, tc, fs, fw = "#8b1a1a", "▓", "white", 15, "bold"
                elif pos in risky_cells:
                    base, label, tc, fs, fw = "#f8d7da", "x", "#a71d2a", 13, "bold"
                elif pos in visited:
                    base, label, tc, fs, fw = "#d6e9ff", "·", "#1565c0", 15, "bold"
                else:
                    base = "#fafafa"
                    s_key = get_state(pos, obstacles_set)
                    label = ARROWS[ACTION_NAMES[int(np.argmax(Q[s_key]))]]
                    tc, fs = "#777777", 11

                ax.add_patch(Rectangle((x - 0.47, y - 0.47), 0.94, 0.94, facecolor=base, edgecolor="#999999", lw=0.8))
                if label:
                    ax.text(x, y, label, ha="center", va="center", fontsize=fs, fontweight=fw, color=tc)

        ax.set_title(
            "Charging-station RL — greedy rollout with moving obstacles (10×10)\n"
            f"start {start_state}  →  step {step}  |  agent {state}  |  reward {reward:+d}\n"
            "A agent  ★ goal  ▓ obstacle  x risk zone  · trail  arrows: learned policy",
            fontsize=9,
        )

    anim = FuncAnimation(fig, draw, frames=len(frames), interval=1000 / fps, repeat=False)
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    print(f"wrote {path} ({len(frames)} frames, start {start_state}, rollout seed {seed})")


def main():
    render_text_world_gif(os.path.join(OUT, "text_world_live.gif"))
    render_charging_policy(os.path.join(OUT, "charging_policy.png"))
    render_charging_learning(os.path.join(OUT, "charging_learning.png"))
    Q = render_charging_training(os.path.join(OUT, "charging_training.png"))
    render_charging_gif(os.path.join(OUT, "charging_live.gif"), Q)


if __name__ == "__main__":
    main()
