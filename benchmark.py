"""Train, validate, and benchmark the maze strategies from the project PDF."""

import argparse
import json
import os
import platform
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import chain, product
from math import comb
from pathlib import Path
from random import Random
from statistics import mean, stdev
from time import perf_counter

from algorithms import EXPLORATION_BASELINES, LEARNERS, fly
from algorithms.local import LocalMaze
from metrics import summarize, timed_simulation
from simulation import LARGER_MAZE_SIZES, MAZE_SIZES, TRAINING_MAZE_SIZES, generate_maze, simulate
from training import train_evolution, train_fly_evolution, train_rl

CONTROLS = ("bfs", "dfs", "marker_only")
SCALING_SPLITS = {
    size: ("test_ood" if size == 21 else f"test_{size}") for size in LARGER_MAZE_SIZES
}
SPLITS = {
    "training": (120, TRAINING_MAZE_SIZES),
    "validation": (30, TRAINING_MAZE_SIZES),
    "test_id": (50, TRAINING_MAZE_SIZES),
    **{name: (50, (size,)) for size, name in SCALING_SPLITS.items()},
}
TEST_SPLITS = tuple(name for name in SPLITS if name.startswith("test_"))
LEARNING_RATES = {"monte_carlo": (0.001, 0.004), "q_learning": (0.0003, 0.001)}
FINAL_EPSILONS = (0.05, 0.15)


def maze_splits(seed, mazes_per_size=50, *, all_sizes=False):
    random = Random(seed)
    used_seeds = set()
    used_layouts = set()
    splits = {}
    prior = {"training", "validation", "test_id", "test_ood", "test_31", "test_41", "test_51"}
    initial = ((name, spec) for name, spec in SPLITS.items() if name in prior)
    extensions = (
        (name, (mazes_per_size, (size,)))
        for size, name in SCALING_SPLITS.items()
    )
    if all_sizes:
        protocol = {
            "training": (12 * len(MAZE_SIZES), MAZE_SIZES),
            "validation": (4 * len(MAZE_SIZES), MAZE_SIZES),
            **{f"test_{size}": (mazes_per_size, (size,)) for size in MAZE_SIZES},
        }
        sets = protocol.items()
    else:
        sets = chain(initial, extensions)
    for name, (count, sizes) in sets:
        split = splits.setdefault(name, [])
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
            split.append(({"size": size, "seed": maze_seed, "loops": loops, "goal": maze["goal"]}, maze))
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

    return select_checkpoint(algorithm, checkpoints, validation, seed)


def select_checkpoint(algorithm, checkpoints, validation, seed, *, require_trained=False):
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
        traces = [simulate(maze, algorithm, weights=weights) for _, maze in validation]
        point = {
            "transitions": transitions,
            "success_rate": mean(bool(trace["path"]) for trace in traces),
            "moves": mean(len(trace["steps"]) - 1 for trace in traces),
        }
        curve.append(point)
        if require_trained and transitions == 0:
            continue
        if best is None or validation_rank(point) > validation_rank(best):
            best = {**point, "weights": deepcopy(weights)}
    if best is None:
        raise ValueError("No trained checkpoint was available within the move budget.")
    return {
        "seed": seed, "train_s": train_s, "training_transitions": curve[-1]["transitions"],
        "checkpoint": best, "curve": curve,
    }


def validation_rank(point):
    return point["success_rate"], -point["moves"]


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


def init_fly_worker(circuit, recurrent, environments, splits, labels, args):
    global _fly_worker_context
    _fly_worker_context = circuit, recurrent, environments, splits, labels, args


def fit_fly_pair(seeds):
    seed, rewire_seed = seeds
    circuit, recurrent, environments, splits, labels, args = _fly_worker_context
    if args.random_wiring_only:
        matrices = {"fly_random": fly.recurrent_matrix(circuit, rewire_seed=rewire_seed, random_wiring=True)}
    else:
        matrices = {"fly": recurrent, "fly_rewired": fly.recurrent_matrix(circuit, rewire_seed=rewire_seed)}
    pair = {}
    for name, (algorithm, visit_markers) in labels.items():
        matrix_name = name if name == "fly_random" else algorithm
        policy = fly.initial_policy(circuit, matrices[matrix_name], seed, visit_markers=visit_markers)
        training = train_fly_evolution(
            policy, environments, seed, args.budget, args.interval, balance_sizes=args.all_sizes,
        )
        run = select_checkpoint(
            algorithm, chain(((0, policy),), training), splits["validation"], seed,
            require_trained=args.all_sizes,
        )
        if algorithm == "fly_rewired":
            run["rewire_seed"] = rewire_seed
        if name == "fly_random":
            run["random_wiring_seed"] = rewire_seed
        for split in splits:
            if not split.startswith("test_"):
                continue
            run[split] = evaluate(algorithm, splits[split], run["checkpoint"]["weights"])
        pair[name] = run
    return pair


def collect_fly_pairs(pairs, labels, steps):
    results = {name: [] for name in labels}
    for index, pair in enumerate(pairs, 1):
        for name, run in pair.items():
            results[name].append(run)
        if index % steps == 0:
            print(f"Completed {index} matched fly pairs", flush=True)
    return results


def fit_fly(environments, splits, args):
    circuit = fly.load_circuit(circuit=args.circuit)
    recurrent = fly.recurrent_matrix(circuit)
    labels = {"fly": ("fly", True), "fly_rewired": ("fly_rewired", True)}
    if args.random_wiring_only:
        labels = {"fly_random": ("fly", True)}
    elif not args.scaling_only:
        labels.update(fly_no_markers=("fly", False), fly_rewired_no_markers=("fly_rewired", False))
    seed_namespace = "FlyWire random wiring" if args.random_wiring_only else "FlyWire rewiring"
    rewiring = Random(f"{seed_namespace} {args.maze_seed}")
    seeds = [(seed, rewiring.getrandbits(32)) for seed in args.training_seeds]
    worker_context = circuit, recurrent, environments, splits, labels, args
    progress_steps = 1 if len(seeds) < 20 else 10
    if args.workers == 1:
        init_fly_worker(*worker_context)
        results = collect_fly_pairs(map(fit_fly_pair, seeds), labels, progress_steps)
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers, initializer=init_fly_worker, initargs=worker_context,
        ) as executor:
            results = collect_fly_pairs(executor.map(fit_fly_pair, seeds), labels, progress_steps)

    models = {}
    methods = {}
    for name, runs in results.items():
        _, visit_markers = labels[name]
        selected = max(runs, key=lambda run: validation_rank(run["checkpoint"]))
        if visit_markers:
            models[name] = selected["checkpoint"]["weights"]
        for run in runs:
            run["checkpoint"].pop("weights")
        methods[name] = {
            "visit_markers": visit_markers,
            "export_seed": selected["seed"] if visit_markers else None,
            "runs": runs,
            "training": across_seeds([
                {key: run[key] for key in ("train_s", "training_transitions")} for run in runs
            ]),
            **{
                name: across_seeds([run[name]["summary"] for run in runs])
                for name in splits if name.startswith("test_")
            },
        }
    details = {
        "neurons": [
            {"root_id": root_id, "cell_type": circuit.labels[cell_type]}
            for root_id, cell_type in zip(circuit.neuron_ids, circuit.cell_types)
        ],
        "edges": int((recurrent != 0).sum()),
        "mutation_sd": 0.05,
        "circuit": args.circuit,
    }
    return models, methods, details


def summarize_differences(rows):
    wins = sum(row["efficiency"] > 1e-12 for row in rows)
    losses = sum(row["efficiency"] < -1e-12 for row in rows)
    decided = wins + losses
    return {
        **across_seeds([{"efficiency": row["efficiency"]} for row in rows])["efficiency"],
        "wins": wins,
        "losses": losses,
        "ties": len(rows) - decided,
        "sign_test_p_two_sided": min(
            1.0, 2 * sum(comb(decided, i) for i in range(min(wins, losses) + 1)) / 2**decided,
        ),
        "per_seed": rows,
    }


def compare_fly_topologies(methods, *, original_name="fly", control_name="fly_rewired"):
    """Pair by training seed and give the familiar and 21-by-21 suites equal pooled weight."""
    original = methods[original_name]["runs"]
    rewired = {run["seed"]: run for run in methods[control_name]["runs"]}
    comparisons = {}
    groups = {name: (name,) for name in original[0] if name.startswith("test_")}
    if "test_id" in groups and "test_ood" in groups:
        groups["pooled"] = ("test_id", "test_ood")
    elif "test_11" in groups:
        groups["pooled"] = tuple(groups)
    for name, splits in groups.items():
        differences = [
            {
                "seed": run["seed"],
                "efficiency": mean(
                    run[split]["summary"]["efficiency"] - rewired[run["seed"]][split]["summary"]["efficiency"]
                    for split in splits
                ),
            }
            for run in original
        ]
        comparisons[name] = summarize_differences(differences)
    return comparisons


def compare_scaling(comparisons):
    """Measure how the topology gap changes between the smallest and largest new sizes."""
    available = [size for size, split in SCALING_SPLITS.items() if size > 21 and split in comparisons]
    smaller_size, larger_size = available[0], available[-1]
    smaller = {
        row["seed"]: row["efficiency"]
        for row in comparisons[SCALING_SPLITS[smaller_size]]["per_seed"]
    }
    shifts = [
        {"seed": row["seed"], "efficiency": row["efficiency"] - smaller[row["seed"]]}
        for row in comparisons[SCALING_SPLITS[larger_size]]["per_seed"]
    ]
    return {
        "smaller_size": smaller_size,
        "larger_size": larger_size,
        "efficiency_gap_change": summarize_differences(shifts),
    }


def run(args):
    splits = maze_splits(args.maze_seed, args.mazes_per_size, all_sizes=args.all_sizes)
    test_splits = tuple(name for name in splits if name.startswith("test_"))
    if args.min_test_size is not None or args.max_test_size is not None:
        test_splits = tuple(name for size, name in SCALING_SPLITS.items()
                            if (args.min_test_size or 21) <= size <= (args.max_test_size or 101))
        splits = {name: rows for name, rows in splits.items() if name in ("training", "validation", *test_splits)}
    environments = [LocalMaze(maze) for _, maze in splits["training"]]
    report = {
        "platform": platform.platform(),
        "processor": platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER"),
        "python": platform.python_version(),
        "maze_seed": args.maze_seed,
        "training_seeds": args.training_seeds,
        "transition_budget": args.budget,
        "checkpoint_interval": args.interval,
        "workers": args.workers,
        "training_protocol": "one maze per size in every evolutionary generation" if args.all_sizes else "legacy",
        "mazes_per_larger_size": args.mazes_per_size,
        "goal_sampling": "uniform over open cells other than the start",
        "validation_selection": (
            "highest completion rate, then fewest mean moves, among trained checkpoints"
            if args.all_sizes else "highest completion rate, then fewest mean moves"
        ),
        "splits": {name: [settings for settings, _ in split] for name, split in splits.items()},
        "methods": {},
    }
    models = {}
    methods = report["methods"]
    for algorithm in () if args.fly_only or args.random_wiring_only else CONTROLS:
        methods[algorithm] = {name: evaluate(algorithm, splits[name]) for name in test_splits}

    for algorithm in () if args.fly_only or args.scaling_only else LEARNERS:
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
            scores = {
                field: mean(run["checkpoint"][field] for run in runs)
                for field in ("success_rate", "moves")
            }
            trials.append({"settings": settings, "runs": runs, "validation": scores})
            print(f"{algorithm} {settings} validation success {scores['success_rate']:.3f}", flush=True)

        selected = max(trials, key=lambda trial: validation_rank(trial["validation"]))
        best_run = max(selected["runs"], key=lambda run: validation_rank(run["checkpoint"]))
        models[algorithm] = {
            "settings": selected["settings"], "seed": best_run["seed"],
            **best_run["checkpoint"],
        }
        for run in selected["runs"]:
            for name in TEST_SPLITS:
                run[name] = evaluate(algorithm, splits[name], run["checkpoint"]["weights"])
        methods[algorithm] = {
            "settings": selected["settings"],
            "trials": trials,
            "training": across_seeds([
                {key: run[key] for key in ("train_s", "training_transitions")} for run in selected["runs"]
            ]),
            **{
                name: across_seeds([run[name]["summary"] for run in selected["runs"]])
                for name in TEST_SPLITS
            },
        }
    if not args.fly_only and not args.scaling_only:
        evaluate_exploration(methods, {name: splits[name] for name in TEST_SPLITS})
    fly_models, fly_methods, report["connectome"] = fit_fly(environments, splits, args)
    methods.update(fly_methods)
    if not args.random_wiring_only:
        report["fly_topology_comparison"] = compare_fly_topologies(fly_methods)
        if not args.all_sizes and sum(name in report["fly_topology_comparison"] for name in SCALING_SPLITS.values() if name != "test_ood") >= 2:
            report["fly_scaling"] = compare_scaling(report["fly_topology_comparison"])
    write_json(args.output, report)
    if args.web_models:
        write_json(args.web_models, models)
    if args.fly_models:
        fly.save_models(args.fly_models, fly_models)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=500_000)
    parser.add_argument("--interval", type=int, default=50_000)
    parser.add_argument("--maze-seed", type=int, default=3107)
    seed_options = parser.add_mutually_exclusive_group()
    seed_options.add_argument("--training-seeds", type=int, nargs="+")
    seed_options.add_argument("--seed-count", type=int, help="train with seeds from zero through count minus one")
    parser.add_argument("--workers", type=int, default=1, help="parallel workers for matched fly training pairs")
    parser.add_argument("--mazes-per-size", type=int, default=50,
                        help="held-out mazes per larger size, at least 50")
    parser.add_argument("--min-test-size", type=int, choices=LARGER_MAZE_SIZES[:-1],
                        help="with --scaling-only, evaluate only sizes at or above this size")
    parser.add_argument("--max-test-size", type=int, choices=LARGER_MAZE_SIZES,
                        help="with --scaling-only, evaluate only sizes at or below this size")
    parser.add_argument("--circuit", choices=fly.CIRCUITS, default="steering")
    parser.add_argument("--all-sizes", action="store_true",
                        help="train and validate on every size, with one test set per size")
    parser.add_argument("--random-wiring-only", action="store_true",
                        help="train only the fixed-edge-count random control for the all-size experiment")
    parser.add_argument("--output", type=Path, default=Path("benchmark-results.json"))
    parser.add_argument("--web-models", type=Path)
    parser.add_argument("--fly-models", type=Path, help="export the selected FlyWire policies as an NPZ archive")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--fly-only", action="store_true", help="skip the search and linear baselines")
    scope.add_argument("--scaling-only", action="store_true",
                       help="compare the two marked fly policies and untrained references")
    args = parser.parse_args()
    if args.budget < 1 or args.interval < 1:
        parser.error("--budget and --interval must be positive")
    if args.mazes_per_size < 50:
        parser.error("--mazes-per-size must be at least 50")
    if (args.min_test_size is not None or args.max_test_size is not None) and not args.scaling_only:
        parser.error("test size filters require --scaling-only")
    if args.min_test_size is not None and args.max_test_size is not None and args.min_test_size > args.max_test_size:
        parser.error("--min-test-size must be at most --max-test-size")
    if args.all_sizes and (not args.scaling_only or args.min_test_size is not None or args.max_test_size is not None):
        parser.error("--all-sizes requires --scaling-only without test-size limits")
    if args.random_wiring_only and (not args.all_sizes or args.fly_models):
        parser.error("--random-wiring-only requires --all-sizes and cannot export app checkpoints")
    if args.workers < 1 or (args.seed_count is not None and args.seed_count < 1):
        parser.error("--workers and --seed-count must be positive")
    if args.training_seeds is None:
        args.training_seeds = list(range(args.seed_count or 3))
    if len(set(args.training_seeds)) != len(args.training_seeds):
        parser.error("--training-seeds must be distinct")
    if (args.fly_only or args.scaling_only) and args.web_models:
        parser.error("--web-models requires the full benchmark with trained linear policies")
    run(args)
