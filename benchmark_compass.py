"""Compare original and scrambled FlyWire compass pathways on landmark blackout."""

import argparse
import json
from pathlib import Path

import numpy as np

from algorithms.compass import Compass, angular_error, geometry, scramble_turn_paths, synapse_weights
from algorithms.fly import load_circuit


TURN_ANGLE = np.pi / 16
TEST_SEED = 864123
REWIRE_SEED = 250316
PRIMARY_STEPS = 4


def trials(seed, episodes, steps, *, sustained):
    rng = np.random.default_rng(seed)
    headings = rng.uniform(-np.pi, np.pi, episodes)
    directions = rng.choice((-1, 1), (steps, episodes))
    if sustained:
        directions[:] = directions[0].copy()
    observations = directions + rng.normal(0, 0.1, directions.shape)
    return headings, directions * TURN_ANGLE, observations


def errors(compass, trial, *, gain=1.0, landmark_visible=False):
    heading, turns, observations = trial
    heading = heading.copy()
    activity = compass.landmark(heading)
    errors_by_step = [angular_error(compass.heading(activity), heading)]
    for turn, observation in zip(turns, observations):
        heading += turn
        if landmark_visible:
            activity = compass.landmark(heading)
        else:
            activity = compass.rotate(activity, observation, gain=gain)
        errors_by_step.append(angular_error(compass.heading(activity), heading))
    return np.rad2deg(np.stack(errors_by_step))


def mean_errors(compass, trial):
    return errors(compass, trial).mean(axis=1).tolist()


def benchmark(rewires):
    circuit = load_circuit(circuit="steering")
    epg, angles, pen_by_side = geometry(circuit)
    weights = synapse_weights(circuit)
    original = Compass.from_weights(weights, epg, angles, pen_by_side)
    held_out = trials(TEST_SEED, 2048, 8, sustained=True)
    reversals = trials(TEST_SEED + 1, 2048, 8, sustained=False)
    original_curve = mean_errors(original, held_out)
    original_score = original_curve[PRIMARY_STEPS]
    controls = []
    for seed in range(REWIRE_SEED, REWIRE_SEED + rewires):
        scrambled_weights = scramble_turn_paths(weights, epg, pen_by_side, seed)
        scrambled = Compass.from_weights(scrambled_weights, epg, angles, pen_by_side)
        controls.append({
            "seed": seed,
            "sustained_turn_error": mean_errors(scrambled, held_out),
            "mixed_turn_error": mean_errors(scrambled, reversals),
        })
    primary = [control["sustained_turn_error"][PRIMARY_STEPS] for control in controls]
    return {
        "neurons_in_extraction": len(circuit.neuron_ids),
        "turn_path_edges_by_side": {
            side: int(np.count_nonzero(weights[np.ix_(epg, pen)]))
            for side, pen in pen_by_side.items()
        },
        "sustained_turn_error": original_curve,
        "mixed_turn_error": mean_errors(original, reversals),
        "visible_landmark_error": errors(original, held_out, landmark_visible=True).mean(axis=1).tolist(),
        "no_turn_feedback_error": errors(original, held_out, gain=0).mean(axis=1).tolist(),
        "rewires": controls,
        "episodes_per_condition": 2048,
        "test_seed": TEST_SEED,
        "turn_angle_degrees": float(np.rad2deg(TURN_ANGLE)),
        "primary_steps": PRIMARY_STEPS,
        "primary_original_error_deg": original_score,
        "primary_mean_rewire_error_deg": float(np.mean(primary)),
        "primary_rank_p_one_sided": (1 + sum(score <= original_score for score in primary)) / (1 + rewires),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rewires", type=int, default=99)
    parser.add_argument("--output", type=Path, default=Path("reports/compass-blackout.json"))
    arguments = parser.parse_args()
    if arguments.rewires < 1:
        parser.error("--rewires must be at least 1")
    result = benchmark(arguments.rewires)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for key in ("primary_original_error_deg", "primary_mean_rewire_error_deg", "primary_rank_p_one_sided"):
        print(key, f"{result[key]:.4f}")


if __name__ == "__main__":
    main()
