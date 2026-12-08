"""FlyWire connectome storage used by the Fly strategy."""

from pathlib import Path

import numpy as np
import pandas as pd

from . import astar

LABEL = "Fly"
DESCRIPTION = "Fly currently uses the A* search strategy."

_DATA_DIR = Path(__file__).resolve().parent.parent / "flyData"
_CELL_TYPES_FILE = _DATA_DIR / "consolidated_cell_types.csv.gz"
_CONNECTIONS_FILE = _DATA_DIR / "connections_princeton.csv.gz"

# These cell types form the small central-complex circuit used by the project.
# The annotation file spells the PEN subtypes out rather than using "PEN" alone.
_CELL_TYPES = {"EPG", "PEG", "PEN_a/PEN1", "PEN_b/PEN2", "Delta7"}


def load_connectome(
    cell_types_file: Path = _CELL_TYPES_FILE,
    connections_file: Path = _CONNECTIONS_FILE,
) -> tuple[tuple[int, ...], np.ndarray]:
    """Load the selected neurons and build their weighted adjacency matrix.

    Matrix row ``i`` is the receiving neuron and column ``j`` is the sending
    neuron, so ``weights @ activity`` gives the total synaptic input to each
    neuron. Multiple connection rows for a neuron pair are summed.
    """
    cell_types = pd.read_csv(cell_types_file, usecols=["root_id", "primary_type"])
    selected = cell_types.loc[
        cell_types["primary_type"].isin(_CELL_TYPES), "root_id"
    ].drop_duplicates()
    neuron_ids = tuple(int(root_id) for root_id in selected)

    if not neuron_ids:
        raise ValueError("No neurons matched the configured FlyWire cell types.")

    neuron_index = {root_id: index for index, root_id in enumerate(neuron_ids)}
    weights = np.zeros((len(neuron_ids), len(neuron_ids)), dtype=np.int64)

    connections = pd.read_csv(
        connections_file,
        usecols=["pre_root_id", "post_root_id", "syn_count"],
        dtype={"pre_root_id": "int64", "post_root_id": "int64", "syn_count": "int64"},
    )
    connections = connections.loc[
        connections["pre_root_id"].isin(neuron_index)
        & connections["post_root_id"].isin(neuron_index)
    ]

    # FlyWire's pre_root_id is the sender; post_root_id is the receiver.
    sender_indices = connections["pre_root_id"].map(neuron_index).to_numpy(dtype=np.intp)
    receiver_indices = connections["post_root_id"].map(neuron_index).to_numpy(dtype=np.intp)
    synapse_counts = connections["syn_count"].to_numpy(dtype=np.int64)
    np.add.at(weights, (receiver_indices, sender_indices), synapse_counts)

    return neuron_ids, weights


# Keep the neuron ordering beside W so downstream code can map each activity
# vector entry to the matching matrix row and column.
NEURON_IDS, W = load_connectome()
NEURON_INDEX = {root_id: index for index, root_id in enumerate(NEURON_IDS)}


def run(maze):
    return astar.run(maze)
