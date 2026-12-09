"""Functional assay of the FlyWire compass pathways in the 260-neuron extraction."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np


GEOMETRY_FILE = Path(__file__).resolve().parents[1] / "flyData" / "compass_geometry.csv"


def geometry(circuit, path=GEOMETRY_FILE):
    with path.open(encoding="utf-8", newline="") as file:
        rows = {int(row["root_id"]): row for row in csv.DictReader(file)}
    epg = np.flatnonzero(circuit.cell_types == circuit.labels.index("EPG"))
    pen = np.flatnonzero(circuit.cell_types == circuit.labels.index("PEN_a/PEN1"))
    epg_angles = np.deg2rad([float(rows[circuit.neuron_ids[i]]["angle_degrees"]) for i in epg])
    pen_sides = np.array([rows[circuit.neuron_ids[i]]["side"] for i in pen])
    return epg, epg_angles, {side: pen[pen_sides == side] for side in ("L", "R")}


def synapse_weights(circuit):
    weights = np.log1p(np.where(circuit.counts >= 5, circuit.counts, 0))
    np.fill_diagonal(weights, 0)
    return weights


def scramble_turn_paths(weights, epg, pen_by_side, seed):
    """Swap PEN1 targets within each side, keeping all other pathways intact."""
    rng = np.random.default_rng(seed)
    rewired = weights.copy()
    for pen in pen_by_side.values():
        block = rewired[np.ix_(epg, pen)]
        receiver, sender = np.nonzero(block)
        for first, second in rng.integers(len(receiver), size=(40 * len(receiver), 2)):
            r1, r2 = receiver[first], receiver[second]
            s1, s2 = sender[first], sender[second]
            if block[r1, s2] or block[r2, s1]:
                continue
            block[r2, s1], block[r1, s2] = block[r1, s1], block[r2, s2]
            block[r1, s1] = block[r2, s2] = 0
            receiver[first], receiver[second] = r2, r1
        rewired[np.ix_(epg, pen)] = block
    return rewired


def transition(weights):
    """Convert a two-synapse pathway to an EPG population transition."""
    totals = weights.sum(axis=0)
    normalized = weights / np.where(totals > 0, totals, 1)
    # Preserve the input state for an EPG with no route through the pathway.
    normalized[np.diag_indices_from(normalized)] += totals == 0
    return normalized


@dataclass(frozen=True)
class Compass:
    angles: np.ndarray
    left: np.ndarray
    right: np.ndarray

    @classmethod
    def from_weights(cls, weights, epg, angles, pen_by_side):
        def feedback(pen):
            return transition(weights[np.ix_(epg, pen)] @ weights[np.ix_(pen, epg)])

        return cls(angles, feedback(pen_by_side["L"]), feedback(pen_by_side["R"]))

    def landmark(self, heading):
        activity = np.exp(4 * np.cos(np.asarray(heading)[..., None] - self.angles))
        return activity / activity.sum(axis=-1, keepdims=True)

    def rotate(self, activity, turn, *, gain=1.0):
        turn = np.asarray(turn)
        strength = np.clip(np.abs(turn) * gain, 0, 1)[..., None]
        left = activity @ self.left.T
        right = activity @ self.right.T
        # Positive azimuth is counterclockwise in the anatomical angle table.
        shifted = np.where((turn > 0)[..., None], left, right)
        return activity + strength * (shifted - activity)

    def heading(self, activity):
        return np.angle(activity @ np.exp(1j * self.angles))

    def turn_response(self, resolution=360, *, uniform=False):
        """Measure how gated FlyWire pathways move a localized EPG activity pattern."""
        angles = np.linspace(-np.pi, np.pi, resolution, endpoint=False)
        patterns = self.landmark(angles)
        baseline = self.heading(patterns)
        shifts = [
            np.angle(np.exp(1j * (self.heading(self.rotate(patterns, direction)) - baseline)))
            for direction in (-1, 1)
        ]
        if uniform:
            # Estimate a single per-side shift by giving all initial headings equal weight.
            shifts = [np.full_like(angles, np.angle(np.mean(np.exp(1j * shift)))) for shift in shifts]
        return StabilizedCompass(angles, *shifts)


@dataclass(frozen=True)
class StabilizedCompass:
    """Hold one activity bump between turns while using connectivity for its displacement."""

    angles: np.ndarray
    clockwise: np.ndarray
    counterclockwise: np.ndarray

    def rotate(self, heading, turn):
        clockwise = np.interp(heading, self.angles, self.clockwise, period=2 * np.pi)
        counterclockwise = np.interp(heading, self.angles, self.counterclockwise, period=2 * np.pi)
        shift = np.where(turn < 0, clockwise, counterclockwise)
        return heading + abs(turn) * shift


def angular_error(estimate, true_heading):
    return np.abs(np.angle(np.exp(1j * (estimate - true_heading))))
