"""Test whether a FlyWire compass supports choosing a return branch in 2D mazes."""

import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np

from algorithms.compass import Compass, geometry, scramble_turn_paths, synapse_weights
from algorithms.fly import load_circuit
from algorithms.local import LocalMaze
from benchmark_compass import REWIRE_SEED, TURN_ANGLE
from simulation import MAZE_SIZES, generate_maze


HOMING_SEED = 621098
TURNS_PER_CORNER = round((np.pi / 2) / TURN_ANGLE)


def outbound_route(environment, rng):
    """Supply a walk to a junction with a shortcut back to the starting square."""
    cells = tuple(environment.options)
    for _ in range(1800):
        home = cell = cells[int(rng.integers(len(cells)))]
        visited = {cell}
        actions = []
        for _ in range(int(rng.integers(6, 16))):
            options = [(a, n) for a, n in environment.options[cell] if n not in visited]
            if not options:
                break
            action, cell = options[int(rng.integers(len(options)))]
            visited.add(cell)
            actions.append(action)
        openings = environment.options[cell]
        if len(actions) < 6 or len(openings) < 3:
            continue
        distances = {home: 0}
        queue = deque([home])
        while queue:
            current = queue.popleft()
            distance = distances[current] + 1
            if distance >= len(actions):
                continue
            for _, neighbor in environment.options[current]:
                if neighbor not in distances:
                    distances[neighbor] = distance
                    queue.append(neighbor)
        best_distance = min(distances.get(neighbor, len(actions)) for _, neighbor in openings)
        best = [a for a, n in openings if distances.get(n, len(actions)) == best_distance]
        backtrack = (actions[-1] + 2) % 4
        if len(best) == 1 and backtrack not in best:
            return actions, [action for action, _ in openings], best[0]
    return None


def layouts(seed, layouts_per_size):
    rng = np.random.default_rng(seed)
    routes = []
    for size in MAZE_SIZES:
        sampled = 0
        while sampled < layouts_per_size:
            maze_seed = int(rng.integers(2**32))
            maze = LocalMaze(generate_maze(size, maze_seed, loops=True))
            route = outbound_route(maze, rng)
            if route is not None:
                routes.append((size, maze_seed, *route))
                sampled += 1
    return routes


def evaluate(compass, routes, seed, *, landmark_visible=False, gain=1.0, stabilize=False, uniform=False):
    """Remember home from outbound displacement, then act using only the local openings."""
    rng = np.random.default_rng(seed)
    count = len(routes)
    action_count = max(len(actions) for _, _, actions, _, _ in routes)
    offsets = rng.uniform(-np.pi, np.pi, count)
    actions = np.array([
        actions + [actions[-1]] * (action_count - len(actions))
        for _, _, actions, _, _ in routes
    ])
    lengths = np.array([len(actions) for _, _, actions, _, _ in routes])
    last = actions[np.arange(count), lengths - 1]
    legal = np.array([
        [(a + direction) % 4 in openings for direction in range(4)]
        for a, (_, _, _, openings, _) in zip(last, routes)
    ])
    correct = (np.array([best for _, _, _, _, best in routes]) - last) % 4
    heading = offsets - actions[:, 0] * np.pi / 2
    activity = compass.landmark(heading)
    estimate = compass.heading(activity)
    position = np.exp(1j * estimate)
    stabilized = compass.turn_response(uniform=uniform) if stabilize else None

    for step in range(1, action_count):
        delta = (actions[:, step - 1] - actions[:, step] + 2) % 4 - 2
        if np.any(abs(delta) > 1):
            raise ValueError("Outbound walks should never immediately reverse.")
        heading += delta * np.pi / 2
        for _ in range(TURNS_PER_CORNER):
            observed = delta + rng.normal(0, 0.1, count) * (delta != 0)
            if landmark_visible:
                continue
            if stabilize:
                estimate = stabilized.rotate(estimate, observed * gain)
            else:
                activity = compass.rotate(activity, observed, gain=gain)
        if landmark_visible:
            activity = compass.landmark(heading)
        if landmark_visible or not stabilize:
            estimate = compass.heading(activity)
        position += (step < lengths) * np.exp(1j * estimate)

    # The policy sees the openings relative to its body, with forward at index 0.
    bearings = estimate[:, None] - np.arange(4) * np.pi / 2
    alignment = (-position[:, None] * np.exp(-1j * bearings)).real
    chosen = np.argmax(np.where(legal, alignment, -np.inf), axis=1)
    return chosen == correct


def benchmark(rewires, layouts_per_size, seed, stabilize, uniform):
    routes = layouts(seed, layouts_per_size)
    layout_noise_seed = seed + 1
    circuit = load_circuit(circuit="steering")
    epg, angles, pen_by_side = geometry(circuit)
    weights = synapse_weights(circuit)
    original = Compass.from_weights(weights, epg, angles, pen_by_side)
    original_correct = evaluate(original, routes, seed + 1, stabilize=stabilize, uniform=uniform)
    visible_correct = evaluate(original, routes, seed + 1, landmark_visible=True)
    stationary_correct = evaluate(original, routes, seed + 1, gain=0, stabilize=stabilize)
    controls = []
    for rewire_seed in range(REWIRE_SEED, REWIRE_SEED + rewires):
        scrambled = Compass.from_weights(
            scramble_turn_paths(weights, epg, pen_by_side, rewire_seed), epg, angles, pen_by_side
        )
        controls.append({
            "seed": rewire_seed,
            "correct_branch": evaluate(
                scrambled, routes, layout_noise_seed, stabilize=stabilize, uniform=uniform
            ).tolist(),
        })
    original_rate = float(original_correct.mean())
    rewire_rates = [float(np.mean(control["correct_branch"])) for control in controls]
    return {
        "layout_seed": seed,
        "stabilized": stabilize,
        "uniform_turn_response": uniform,
        "mazes": [
            {"size": size, "seed": seed, "outbound_actions": actions, "openings": openings, "shortest_return": best}
            for size, seed, actions, openings, best in routes
        ],
        "original_correct_branch": original_correct.tolist(),
        "visible_correct_branch": visible_correct.tolist(),
        "no_turn_feedback_correct_branch": stationary_correct.tolist(),
        "rewires": controls,
        "original_accuracy": original_rate,
        "landmark_visible_accuracy": float(visible_correct.mean()),
        "no_turn_feedback_accuracy": float(stationary_correct.mean()),
        "mean_rewired_accuracy": float(np.mean(rewire_rates)),
        "uniform_random_accuracy": float(np.mean([1 / len(openings) for _, _, _, openings, _ in routes])),
        "non_backtracking_random_accuracy": float(np.mean([1 / (len(o) - 1) for _, _, _, o, _ in routes])),
        "rank_p_one_sided": (1 + sum(rate >= original_rate for rate in rewire_rates)) / (1 + rewires),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rewires", type=int, default=99)
    parser.add_argument("--layouts-per-size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=HOMING_SEED)
    parser.add_argument("--stabilize", action="store_true")
    parser.add_argument("--uniform-turn-response", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("reports/compass-homing.json"))
    arguments = parser.parse_args()
    if min(arguments.rewires, arguments.layouts_per_size) < 1:
        parser.error("--rewires and --layouts-per-size must both be at least 1")
    if arguments.uniform_turn_response and not arguments.stabilize:
        parser.error("--uniform-turn-response requires --stabilize")
    result = benchmark(
        arguments.rewires, arguments.layouts_per_size, arguments.seed,
        arguments.stabilize, arguments.uniform_turn_response,
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for key, value in result.items():
        if key.endswith(("accuracy", "one_sided")):
            print(key, f"{value:.4f}")


if __name__ == "__main__":
    main()
