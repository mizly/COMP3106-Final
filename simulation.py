from functools import lru_cache
from json import load
from math import ceil
from pathlib import Path
from random import Random

from algorithms import ALGORITHMS, EXPLORATION_BASELINES, LEARNERS, STRATEGIES, astar
from algorithms.local import LocalMaze, greedy_choice, rollout, run_linear

DIRECTIONS = ((0, -1), (1, 0), (0, 1), (-1, 0))
UINT32_MASK = 2**32 - 1


def seeded_random(seed):
    # Mulberry32 preserves the maze layouts produced by the original JavaScript app.
    state = seed
    while True:
        state = (state + 0x6D2B79F5) & UINT32_MASK
        value = ((state ^ (state >> 15)) * (state | 1)) & UINT32_MASK
        value ^= (value + (value ^ (value >> 7)) * (value | 61)) & UINT32_MASK
        yield (value ^ (value >> 14)) / (UINT32_MASK + 1)


def generate_maze(size, seed, loops):
    random = seeded_random(seed)
    passages = [False] * (size * size)
    start = size + 1
    goal = size * (size - 2) + size - 2
    stack = [start]
    passages[start] = True

    while stack:
        cell = stack[-1]
        y, x = divmod(cell, size)
        choices = []
        for dx, dy in DIRECTIONS:
            next_x = x + dx * 2
            next_y = y + dy * 2
            if 0 < next_x < size - 1 and 0 < next_y < size - 1:
                neighbor = next_y * size + next_x
                if not passages[neighbor]:
                    choices.append((cell + dy * size + dx, neighbor))

        if choices:
            wall, neighbor = choices[int(next(random) * len(choices))]
            passages[wall] = passages[neighbor] = True
            stack.append(neighbor)
        else:
            stack.pop()

    if loops:
        walls = [
            y * size + x
            for y in range(1, size - 1)
            for x in range(1, size - 1)
            if x % 2 != y % 2 and not passages[y * size + x]
        ]
        for _ in range(ceil(len(walls) * 0.16)):
            index = int(next(random) * len(walls))
            passages[walls[index]] = True
            walls[index] = walls[-1]
            walls.pop()

    return {"size": size, "open": passages, "start": start, "goal": goal}


@lru_cache(maxsize=1)
def web_models():
    with Path(__file__).with_name("baseline_models.json").open(encoding="utf-8") as file:
        return load(file)


def simulate(maze, algorithm, *, seed=0, weights=None, utilities=False):
    learner = EXPLORATION_BASELINES.get(algorithm, algorithm)
    if learner in LEARNERS:
        if weights is None:
            weights = web_models()[learner]["weights"]
        return run_linear(maze, weights, utilities=utilities, explore=algorithm in EXPLORATION_BASELINES)
    if algorithm == "astar_euclidean":
        return astar.run(maze, euclidean=True)
    if algorithm == "random_local":
        random = Random(seed)
        return rollout(LocalMaze(maze), lambda features, options: random.choice(options))
    if algorithm == "greedy_local":
        return rollout(LocalMaze(maze), greedy_choice)
    return STRATEGIES.get(algorithm, STRATEGIES["bfs"]).run(maze)
