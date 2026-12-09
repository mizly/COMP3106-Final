import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from algorithms import fly
from simulation import generate_maze


class CircuitSelectionTest(unittest.TestCase):
    def test_random_wiring_keeps_edge_count_without_preserving_node_degrees(self):
        counts = np.zeros((8, 8), dtype=np.int64)
        counts[1:, 0] = np.arange(5, 12)
        circuit = fly.Connectome(tuple(range(8)), np.zeros(8, dtype=np.intp), counts)

        original = fly.recurrent_matrix(circuit)
        random = fly.recurrent_matrix(circuit, rewire_seed=23, random_wiring=True)
        self.assertTrue(np.array_equal(random, fly.recurrent_matrix(circuit, rewire_seed=23, random_wiring=True)))
        self.assertEqual(np.count_nonzero(random), np.count_nonzero(original))
        self.assertFalse(np.any(np.diag(random)))
        self.assertFalse(np.array_equal(np.count_nonzero(random, axis=0), np.count_nonzero(original, axis=0)))
        self.assertFalse(np.array_equal(np.count_nonzero(random, axis=1), np.count_nonzero(original, axis=1)))
        self.assertAlmostEqual(float(random.sum(axis=1).max()), 0.9, places=6)
        expected = np.sort(original[original != 0]) / original.max()
        actual = np.sort(random[random != 0]) / random.max()
        np.testing.assert_allclose(actual, expected)

    def test_expansion_preserves_compass_ids_and_adds_directed_connections(self):
        with TemporaryDirectory() as directory:
            cell_file = Path(directory) / "cell_types.csv"
            edge_file = Path(directory) / "connections.csv"
            cell_file.write_text("root_id,primary_type\n12,PFL3\n11,EPG\n13,FC2A\n", encoding="utf-8")
            edge_file.write_text(
                "pre_root_id,post_root_id,syn_count\n11,12,3\n11,12,4\n13,12,8\n",
                encoding="utf-8",
            )
            compass = fly.load_circuit(cell_file, edge_file)
            expanded = fly.load_circuit(cell_file, edge_file, circuit="steering")

        self.assertEqual(expanded.neuron_ids, (*compass.neuron_ids, 12, 13))
        self.assertEqual(expanded.counts[1, 0], 7)
        self.assertEqual(expanded.counts[1, 2], 8)
        self.assertEqual(expanded.counts[0, 1], 0)
        recurrent = fly.recurrent_matrix(expanded)
        self.assertEqual(np.count_nonzero(recurrent), 2)
        policy = fly.initial_policy(expanded, recurrent, 0)
        trace = fly.run(generate_maze(11, 42, True), policy=policy, utilities=True)
        self.assertIn("PFL3", trace["activity_labels"])
        self.assertIn("FC2A", trace["activity_labels"])
        self.assertEqual(len(trace["decisions"][0]["activity"]), len(expanded.labels))
