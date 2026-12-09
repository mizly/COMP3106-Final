"""Project performance measures for an individual maze and a maze split."""

from statistics import mean
from time import perf_counter_ns

from algorithms import bfs
from simulation import simulate


def shortest_moves(maze):
    path = bfs.run(maze)["path"]
    return len(path) - 1 if path else None


def measure(trace, optimum, elapsed_ns):
    success = bool(trace["path"])
    trajectory = trace.get("trajectory", False)
    moves = max(0, len(trace["steps"] if trajectory else trace["path"]) - 1)
    return {
        "success": success,
        "efficiency": (optimum / max(moves, optimum) if optimum else 1.0) if success else 0.0,
        "path_stretch": ((moves / optimum) if optimum else 1.0) if success else None,
        "moves": moves,
        "revisit_rate": (len(trace["steps"]) - len(set(trace["steps"]))) / max(1, moves) if trajectory else None,
        "shortest_moves": optimum,
        "search_expansions": None if trajectory else len(trace["steps"]),
        "test_ms": elapsed_ns / 1_000_000,
    }


def timed_simulation(maze, algorithm, *, seed=0, weights=None, utilities=False):
    started = perf_counter_ns()
    trace = simulate(maze, algorithm, seed=seed, weights=weights, utilities=utilities)
    elapsed = perf_counter_ns() - started
    optimum = len(trace["path"]) - 1 if algorithm == "bfs" and trace["path"] else shortest_moves(maze)
    return trace, measure(trace, optimum, elapsed)


def summarize(rows):
    fields = ("efficiency", "path_stretch", "moves", "revisit_rate", "search_expansions", "test_ms")
    result = {"maze_count": len(rows), "success_rate": mean(row["success"] for row in rows)}
    for field in fields:
        values = [row[field] for row in rows if row[field] is not None]
        result[field] = mean(values) if values else None
    return result
