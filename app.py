from flask import Flask, jsonify, render_template, request

from algorithms import EXPLORATION_BASELINES, fly
from metrics import timed_simulation
from simulation import ALGORITHMS, LEARNERS, MAZE_SIZES, generate_maze, web_models

app = Flask(__name__)

MAX_SEED = 2**32 - 1
MIN_MAZE_SIZE, MAX_MAZE_SIZE = min(MAZE_SIZES), max(MAZE_SIZES)
DEFAULT_SETTINGS = {"size": 21, "seed": 3106, "loops": True, "algorithm": "dfs_walk"}


def run_simulation(settings):
    maze = generate_maze(settings["size"], settings["seed"], settings["loops"])
    algorithm = settings["algorithm"]
    learner = EXPLORATION_BASELINES.get(algorithm, algorithm)
    learned = learner in LEARNERS
    weights = web_models()[learner]["weights"] if learned else None
    trace, metrics = timed_simulation(
        maze, algorithm, seed=settings["seed"], weights=weights,
        utilities=learned or algorithm in fly.ALGORITHMS or algorithm == "marker_only",
    )
    return {
        "settings": settings,
        "maze": maze,
        "trace": trace,
        "metrics": metrics,
    }


@app.get("/")
def index():
    return render_template(
        "index.html",
        initial=run_simulation(DEFAULT_SETTINGS),
        algorithms=ALGORITHMS,
        sizes=MAZE_SIZES,
        min_size=MIN_MAZE_SIZE,
        max_size=MAX_MAZE_SIZE,
        max_seed=MAX_SEED,
    )


@app.get("/api/simulation")
def simulation():
    try:
        size = int(request.args.get("size", DEFAULT_SETTINGS["size"]))
        seed = int(request.args.get("seed", DEFAULT_SETTINGS["seed"]))
    except ValueError:
        return jsonify(error="Size and seed must be integers."), 400

    if not MIN_MAZE_SIZE <= size <= MAX_MAZE_SIZE:
        return jsonify(error=f"Size must be between {MIN_MAZE_SIZE} and {MAX_MAZE_SIZE}."), 400
    if not 0 <= seed <= MAX_SEED:
        return jsonify(error=f"Seed must be between 0 and {MAX_SEED}."), 400

    loops = request.args.get("loops", "true")
    if loops not in ("true", "false"):
        return jsonify(error="Loops must be true or false."), 400

    algorithm = request.args.get("algorithm", DEFAULT_SETTINGS["algorithm"])
    if algorithm not in ALGORITHMS:
        return jsonify(error="Unknown simulation algorithm."), 400
    if algorithm in fly.ALGORITHMS and not fly.MODEL_FILE.is_file():
        return jsonify(error="Fly checkpoints are unavailable. Train them with benchmark.py --fly-models."), 503

    return jsonify(run_simulation({
        "size": size,
        "seed": seed,
        "loops": loops == "true",
        "algorithm": algorithm,
    }))
