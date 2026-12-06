"""Train, validate, and benchmark the maze strategies from the project PDF."""

import argparse
import json
import platform
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean, stdev
from time import perf_counter

from algorithms import EXPLORATION_BASELINES, LEARNERS
from algorithms.local import LocalMaze
from metrics import summarize, timed_simulation
from simulation import generate_maze
from training import train_evolution, train_rl

CONTROLS = ("bfs", "dfs", "astar", "astar_euclidean", "random_local", "greedy_local")
SPLITS = {
    "training": (120, (11, 15)),
    "validation": (30, (11, 15)),
    "test_id": (50, (11, 15)),
    "test_ood": (50, (21,)),
}
LEARNING_RATES = {"monte_carlo": (0.001, 0.004), "q_learning": (0.0003, 0.001)}
FINAL_EPSILONS = (0.05, 0.15)


def maze_splits(seed):
    random = Random(seed)
    used_seeds = set()
    used_layouts = set()
    splits = {}
    for name, (count, sizes) in SPLITS.items():
        split = []
        while len(split) < count:
            index = len(split)
            maze_seed = random.getrandbits(32)
            if maze_seed in used_seeds:
                continue
            size = sizes[index % len(sizes)]
            loops = index // len(sizes) % 2 == 0
            maze = generate_maze(size, maze_seed, loops)
            layout = (size, tuple(maze["open"]))
            if layout in used_layouts:
                continue
            used_seeds.add(maze_seed)
            used_layouts.add(layout)
            split.append(({"size": size, "seed": maze_seed, "loops": loops}, maze))
        splits[name] = split
    return splits


def evaluate(algorithm, mazes, weights=None):
    rows = [
        {**settings, **timed_simulation(maze, algorithm, seed=settings["seed"], weights=weights)[1]}
        for settings, maze in mazes
    ]
    return {"summary": summarize(rows), "mazes": rows}


def fit(algorithm, environments, validation, seed, budget, interval, settings):
    if algorithm == "evolved_linear":
        checkpoints = train_evolution(environments, seed, budget, interval, **settings)
    else:
        checkpoints = train_rl(algorithm, environments, seed, budget, interval, **settings)

    curve = []
    best = None
    train_s = 0.0
    while True:
        started = perf_counter()
        checkpoint = next(checkpoints, None)
        train_s += perf_counter() - started
        if checkpoint is None:
            break
        transitions, weights = checkpoint
        scores = evaluate(algorithm, validation, weights)["summary"]
        point = {
            "transitions": transitions,
            "efficiency": scores["efficiency"],
            "success_rate": scores["success_rate"],
        }
        curve.append(point)
        if best is None or point["efficiency"] > best["efficiency"]:
            best = {**point, "weights": [row[:] for row in weights]}
    return {
        "seed": seed, "train_s": train_s, "training_transitions": curve[-1]["transitions"],
        "checkpoint": best, "curve": curve,
    }


def across_seeds(rows):
    result = {}
    for field in rows[0]:
        values = [row[field] for row in rows if row[field] is not None]
        result[field] = None if not values else {
            "mean": mean(values),
            "sd": stdev(values) if len(values) > 1 else None,
        }
    return result


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def evaluate_exploration(methods, test_splits):
    for variant, baseline in EXPLORATION_BASELINES.items():
        method = methods[baseline]
        selected = next(trial for trial in method["trials"] if trial["settings"] == method["settings"])
        runs = [
            {"seed": run["seed"], **{
                name: evaluate(variant, mazes, run["checkpoint"]["weights"])
                for name, mazes in test_splits.items()
            }}
            for run in selected["runs"]
        ]
        methods[variant] = {
            "baseline": baseline,
            "runs": runs,
            **{
                name: across_seeds([run[name]["summary"] for run in runs])
                for name in test_splits
            },
        }


def run(args):
    splits = maze_splits(args.maze_seed)
    environments = [LocalMaze(maze, training=True) for _, maze in splits["training"]]
    test_splits = ("test_id", "test_ood")
    report = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "maze_seed": args.maze_seed,
        "training_seeds": args.training_seeds,
        "transition_budget": args.budget,
        "checkpoint_interval": args.interval,
        "splits": {name: [settings for settings, _ in split] for name, split in splits.items()},
        "methods": {},
    }
    models = {}
    methods = report["methods"]
    for algorithm in CONTROLS:
        methods[algorithm] = {name: evaluate(algorithm, splits[name]) for name in test_splits}

    for algorithm in LEARNERS:
        settings_grid = [{"mutation_sd": 0.05}] if algorithm == "evolved_linear" else [
            {"rate": rate, "final_epsilon": epsilon}
            for rate, epsilon in product(LEARNING_RATES[algorithm], FINAL_EPSILONS)
        ]
        trials = []
        for settings in settings_grid:
            runs = [
                fit(algorithm, environments, splits["validation"], seed, args.budget, args.interval, settings)
                for seed in args.training_seeds
            ]
            score = mean(run["checkpoint"]["efficiency"] for run in runs)
            trials.append({"settings": settings, "runs": runs, "validation_efficiency": score})
            print(f"{algorithm} {settings} validation efficiency {score:.3f}", flush=True)

        selected = max(trials, key=lambda trial: trial["validation_efficiency"])
        best_run = max(selected["runs"], key=lambda run: run["checkpoint"]["efficiency"])
        models[algorithm] = {
            "settings": selected["settings"], "seed": best_run["seed"],
            **best_run["checkpoint"],
        }
        for run in selected["runs"]:
            for name in test_splits:
                run[name] = evaluate(algorithm, splits[name], run["checkpoint"]["weights"])
        methods[algorithm] = {
            "settings": selected["settings"],
            "trials": trials,
            "training": across_seeds([
                {key: run[key] for key in ("train_s", "training_transitions")} for run in selected["runs"]
            ]),
            **{
                name: across_seeds([run[name]["summary"] for run in selected["runs"]])
                for name in test_splits
            },
        }
    evaluate_exploration(methods, {name: splits[name] for name in test_splits})
    write_json(args.output, report)
    if args.web_models:
        write_json(args.web_models, models)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=500_000)
    parser.add_argument("--interval", type=int, default=50_000)
    parser.add_argument("--maze-seed", type=int, default=3107)
    parser.add_argument("--training-seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--output", type=Path, default=Path("benchmark-results.json"))
    parser.add_argument("--web-models", type=Path)
    args = parser.parse_args()
    if args.budget < 1 or args.interval < 1:
        parser.error("--budget and --interval must be positive")
    if len(set(args.training_seeds)) != len(args.training_seeds):
        parser.error("--training-seeds must be distinct")
    run(args)
