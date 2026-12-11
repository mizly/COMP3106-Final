"""FlyWire circuit extraction and recurrent navigation in the 2D maze."""

import csv
import gzip
from dataclasses import dataclass, replace
from functools import lru_cache
from math import tanh
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .local import (ACTION_COUNT, FEATURE_COUNT, LocalMaze, least_visited,
                    quadratic_choices, rollout, visit_decision)

LABEL = "Original fly (markers on)"
DESCRIPTION = "A FlyWire recurrent policy trained with a quadratic cost for revisits."
ALGORITHMS = {
    "fly": (LABEL, DESCRIPTION),
    "fly_rewired": ("Rewired fly (markers on)", "A degree-preserving rewired circuit trained with the same quadratic visit cost."),
    "fly_no_markers": ("Original fly (markers off)", "The trained original circuit ranks legal moves by its raw scores."),
    "fly_rewired_no_markers": ("Rewired fly (markers off)", "The trained rewired circuit ranks legal moves by its raw scores."),
}
_MARKERS_OFF_CHECKPOINTS = {"fly_no_markers": "fly", "fly_rewired_no_markers": "fly_rewired"}

_ROOT = Path(__file__).resolve().parent.parent
_DATA_DIR = _ROOT / "flyData"
_CELL_TYPES_FILE = _DATA_DIR / "consolidated_cell_types.csv.gz"
_CONNECTIONS_FILE = _DATA_DIR / "connections_princeton.csv.gz"
MODEL_FILE = _ROOT / "fly_models.npz"
CELL_TYPES = ("EPG", "PEG", "PEN_a/PEN1", "PEN_b/PEN2", "Delta7")
CIRCUITS = {
    "compass": CELL_TYPES,
    "pfl3": (*CELL_TYPES, "PFL3"),
    "steering": (*CELL_TYPES, "PFL3", "FC2A", "FC2B", "FC2C"),
}
_MODEL_FIELDS = ("recurrent", "cell_types", "projection", "bias", "leak_logits", "readout")


@dataclass(frozen=True)
class Connectome:
    neuron_ids: tuple[int, ...]
    cell_types: np.ndarray
    counts: np.ndarray
    labels: tuple[str, ...] = CELL_TYPES


def _open_csv(path):
    opener = gzip.open if Path(path).suffix == ".gz" else open
    return opener(path, "rt", encoding="utf-8", newline="")


@lru_cache(maxsize=len(CIRCUITS))
def load_circuit(cell_types_file=_CELL_TYPES_FILE, connections_file=_CONNECTIONS_FILE, *, circuit="compass"):
    """Aggregate directed synapse counts with receivers as rows and senders as columns."""
    labels = CIRCUITS[circuit]
    type_index = {label: index for index, label in enumerate(labels)}
    with _open_csv(cell_types_file) as file:
        cells = {}
        for row in csv.DictReader(file):
            label = row["primary_type"]
            if label in type_index:
                cells.setdefault(row["root_id"], type_index[label])
    if not cells:
        raise ValueError("No neurons matched the configured FlyWire cell types.")

    # Keep the compass neurons in their original order when adding populations.
    cells = dict(sorted(cells.items(), key=lambda item: item[1] >= len(CELL_TYPES)))
    neuron_index = {root_id: index for index, root_id in enumerate(cells)}
    counts = np.zeros((len(cells), len(cells)), dtype=np.int64)
    with _open_csv(connections_file) as file:
        rows = csv.reader(file)
        columns = next(rows)
        pre, post, synapses = map(columns.index, ("pre_root_id", "post_root_id", "syn_count"))
        for row in rows:
            sender = neuron_index.get(row[pre])
            if sender is not None:
                receiver = neuron_index.get(row[post])
                if receiver is not None:
                    counts[receiver, sender] += int(row[synapses])
    cell_types = np.array(list(cells.values()), dtype=np.intp)
    return Connectome(tuple(map(int, cells)), cell_types, counts, labels)


def load_connectome(cell_types_file=_CELL_TYPES_FILE, connections_file=_CONNECTIONS_FILE, *, circuit="compass"):
    graph = load_circuit(cell_types_file, connections_file, circuit=circuit)
    return graph.neuron_ids, graph.counts.copy()


def __getattr__(name):
    # Keep the original extraction attributes available without reading FlyWire at app startup.
    if name not in {"NEURON_IDS", "NEURON_INDEX", "W"}:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    neuron_ids, counts = load_connectome()
    globals().update(NEURON_IDS=neuron_ids, NEURON_INDEX=dict(zip(neuron_ids, range(len(neuron_ids)))), W=counts)
    return globals()[name]


def recurrent_matrix(circuit, *, rewire_seed=None, random_wiring=False):
    counts = np.where(circuit.counts >= 5, circuit.counts, 0)
    np.fill_diagonal(counts, 0)
    receiver, sender = np.nonzero(counts)
    if not len(receiver):
        raise ValueError("The selected FlyWire circuit has no edges after thresholding.")
    weights = np.log1p(counts[receiver, sender]).astype(np.float32)
    if random_wiring:
        if rewire_seed is None:
            raise ValueError("A seed is required for random wiring.")
        rng = np.random.default_rng(rewire_seed % 2**64)
        size = len(circuit.neuron_ids)
        # Sample distinct directed pairs from a list that excludes self-connections.
        pairs = rng.choice(size * (size - 1), size=len(weights), replace=False)
        receiver, sender = np.divmod(pairs, size - 1)
        sender += sender >= receiver
        weights = rng.permutation(weights)
    elif rewire_seed is not None:
        rng = np.random.default_rng(rewire_seed % 2**64)
        edges = set(zip(receiver.tolist(), sender.tolist()))
        swaps = 0
        for first, second in rng.integers(len(edges), size=(40 * len(edges), 2)):
            r1, r2 = receiver[first], receiver[second]
            s1, s2 = sender[first], sender[second]
            if r1 == s2 or r2 == s1 or (r1, s2) in edges or (r2, s1) in edges:
                continue
            edges.difference_update(((r1, s1), (r2, s2)))
            edges.update(((r1, s2), (r2, s1)))
            sender[first], sender[second] = s2, s1
            swaps += 1
            if swaps == 10 * len(edges):
                break
        weights = rng.permutation(weights)
    recurrent = np.zeros(counts.shape, dtype=np.float32)
    recurrent[receiver, sender] = weights
    recurrent *= np.float32(0.9) / recurrent.sum(axis=1).max()
    return recurrent


@dataclass(frozen=True)
class FlyPolicy:
    """Small leaky RNN following the recurrence in Wang and Chen's fly-gym."""

    recurrent: np.ndarray
    cell_types: np.ndarray
    projection: np.ndarray
    bias: np.ndarray
    leak_logits: np.ndarray
    readout: np.ndarray
    visit_markers: bool = True
    activity_labels: tuple[str, ...] = CELL_TYPES
    visit_cost: float = 0.0
    score_limit: float = 0.0

    def leaks(self):
        return (1 / (1 + np.exp(-self.leak_logits)))[self.cell_types]

    def with_readout(self, readout):
        return replace(self, readout=readout)

    def step(self, state, observation, leaks):
        drive = np.einsum("ij,j->i", self.recurrent, state)
        drive += self.bias + np.einsum("ij,j->i", self.projection, observation)
        state = state + leaks * (np.tanh(drive) - state)
        scores = np.einsum("ij,j->i", self.readout[:, 1:], state) + self.readout[:, 0]
        return state, scores

    def controller(self, *, record=False):
        """Create a fresh controller and trace for one episode."""
        state = np.zeros_like(self.bias)
        leaks = self.leaks()
        decisions = []
        type_counts = np.bincount(self.cell_types, minlength=len(self.activity_labels))

        def choose(features, options, visits):
            nonlocal state
            observation = np.asarray(features[1:], dtype=np.float32)
            state, scores = self.step(state, observation, leaks)
            if self.score_limit:
                scores = [self.score_limit * tanh(score) for score in scores]
            if self.visit_markers and self.visit_cost:
                raw_scores = [float(scores[valid]) for valid, _ in options]
                adjusted = quadratic_choices(options, visits, self.visit_cost, raw_scores)
                action, neighbor = options[max(range(len(options)), key=adjusted.__getitem__)]
            else:
                candidates = least_visited(options, visits) if self.visit_markers else options
                action, neighbor = max(candidates, key=lambda option: scores[option[0]])
            if record:
                activity = np.bincount(self.cell_types, weights=np.abs(state), minlength=len(self.activity_labels))
                activity = (activity / np.maximum(type_counts, 1)).tolist()
                if self.visit_markers and self.visit_cost:
                    decision = visit_decision(options, action, raw_scores, adjusted, visits)
                    decision["activity"] = activity
                    decisions.append(decision)
                    return action, neighbor
                values = [None] * ACTION_COUNT
                markers = [None] * ACTION_COUNT
                for valid, dest in options:
                    values[valid] = float(scores[valid])
                    markers[valid] = visits.get(dest, 0)
                decision = {
                    "action": action,
                    "values": values,
                    "activity": activity,
                }
                if self.visit_markers:
                    greedy, _ = max(options, key=lambda option: scores[option[0]])
                    decision.update(markers=markers, explored=action != greedy)
                decisions.append(decision)
            return action, neighbor

        return choose, decisions


def initial_policy(circuit, recurrent, seed, *, visit_markers=True, visit_cost=0.0, score_limit=0.0):
    rng = np.random.default_rng(seed % 2**64)
    count = len(circuit.neuron_ids)
    return FlyPolicy(
        recurrent, circuit.cell_types,
        rng.normal(0, 0.6, size=(count, FEATURE_COUNT - 1)).astype(np.float32),
        np.zeros(count, dtype=np.float32),
        np.zeros(len(circuit.labels), dtype=np.float32),
        rng.normal(0, 0.05, size=(ACTION_COUNT, count + 1)).astype(np.float32),
        visit_markers=visit_markers,
        activity_labels=circuit.labels,
        visit_cost=visit_cost,
        score_limit=score_limit,
    )


def save_models(path, models):
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        f"{algorithm}_{field}": getattr(policy, field)
        for algorithm, policy in models.items()
        for field in _MODEL_FIELDS
    }
    arrays.update({f"{algorithm}_activity_labels": policy.activity_labels for algorithm, policy in models.items()})
    arrays.update({f"{algorithm}_visit_cost": policy.visit_cost for algorithm, policy in models.items()})
    arrays.update({f"{algorithm}_score_limit": policy.score_limit for algorithm, policy in models.items()})
    file = NamedTemporaryFile(dir=path.parent, delete=False)
    temporary = Path(file.name)
    try:
        with file:
            np.savez_compressed(file, **arrays)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


@lru_cache(maxsize=len(ALGORITHMS))
def web_policy(algorithm):
    if algorithm in _MARKERS_OFF_CHECKPOINTS:
        return replace(web_policy(_MARKERS_OFF_CHECKPOINTS[algorithm]), visit_markers=False)

    with np.load(MODEL_FILE, allow_pickle=False) as archive:
        labels = f"{algorithm}_activity_labels"
        visit_cost = f"{algorithm}_visit_cost"
        score_limit = f"{algorithm}_score_limit"
        return FlyPolicy(
            **{field: archive[f"{algorithm}_{field}"] for field in _MODEL_FIELDS},
            activity_labels=tuple(archive[labels].tolist()) if labels in archive else CELL_TYPES,
            visit_cost=float(archive[visit_cost]) if visit_cost in archive else 0.0,
            score_limit=float(archive[score_limit]) if score_limit in archive else 0.0,
        )


def run(maze, *, policy=None, utilities=False):
    if policy is None:
        policy = web_policy("fly")
    choose, decisions = policy.controller(record=utilities)
    trace = rollout(LocalMaze(maze), choose, visit_aware=True)
    if utilities:
        trace.update(decisions=decisions, activity_labels=policy.activity_labels)
    return trace
