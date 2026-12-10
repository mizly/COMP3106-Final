"""Project performance measures for an individual maze and a maze split."""

from collections import deque
from math import log
from statistics import mean
from time import perf_counter_ns

from algorithms._shared import neighbors
from simulation import simulate

EFFICIENCY_METRIC = "1 / (1 + ln(moves / shortest_moves)) for success; 0 for failure"


def shortest_moves(maze):
    start, goal = maze["start"], maze["goal"]
    distances = {start: 0}
    frontier = deque([start])
    while frontier:
        cell = frontier.popleft()
        if cell == goal:
            return distances[cell]
        for neighbor in neighbors(maze, cell):
            if neighbor not in distances:
                distances[neighbor] = distances[cell] + 1
                frontier.append(neighbor)
    return None


def route_efficiency(success, moves, shortest):
    if not success:
        return 0.0
    if moves == 0:
        return 1.0
    return 1 / (1 + log(moves / shortest))


def measure(trace, optimum, elapsed_ns):
    success = bool(trace["path"])
    steps = trace["steps"]
    moves = max(0, len(steps) - 1)
    return {
        "success": success,
        "efficiency": route_efficiency(success, moves, optimum),
        "path_stretch": ((moves / optimum) if optimum else 1.0) if success else None,
        "moves": moves,
        "revisit_rate": (len(steps) - len(set(steps))) / max(1, moves),
        "shortest_moves": optimum,
        "test_ms": elapsed_ns / 1_000_000,
    }


def timed_simulation(maze, algorithm, *, seed=0, weights=None, utilities=False):
    started = perf_counter_ns()
    trace = simulate(maze, algorithm, seed=seed, weights=weights, utilities=utilities)
    elapsed = perf_counter_ns() - started
    optimum = shortest_moves(maze)
    return trace, measure(trace, optimum, elapsed)


def summarize(rows):
    fields = ("efficiency", "path_stretch", "moves", "revisit_rate", "test_ms")
    result = {"maze_count": len(rows), "success_rate": mean(row["success"] for row in rows)}
    for field in fields:
        values = [row[field] for row in rows if row[field] is not None]
        result[field] = mean(values) if values else None
    return result
