import unittest

import numpy as np

from algorithms.compass import Compass, angular_error, scramble_turn_paths, transition


class CompassTest(unittest.TestCase):
    def test_targeted_rewire_preserves_degrees_and_other_pathways(self):
        epg = np.arange(8)
        side = {"L": np.arange(8, 12), "R": np.arange(12, 16)}
        weights = np.random.default_rng(42).integers(0, 10, (17, 17)).astype(float)
        weights[weights < 5] = 0
        rewired = scramble_turn_paths(weights, epg, side, 42)
        outside = np.ones(weights.shape, dtype=bool)
        for pen in side.values():
            ix = np.ix_(epg, pen)
            outside[ix] = False
            block, control = weights[ix], rewired[ix]
            for axis in (0, 1):
                np.testing.assert_array_equal((block > 0).sum(axis), (control > 0).sum(axis))
            np.testing.assert_array_equal(np.sort(block, axis=0), np.sort(control, axis=0))
            self.assertFalse(np.array_equal(block, control))
        np.testing.assert_array_equal(weights[outside], rewired[outside])

    def test_transition_conserves_activity_and_applies_signed_turns(self):
        angles = np.arange(4) * np.pi / 2
        left = np.roll(np.eye(4), 1, axis=0)
        right = left.T
        compass = Compass(angles, left, right)
        initial = compass.landmark(0)
        heading = compass.heading(compass.rotate(initial, np.array([-1, 0, 1])))
        np.testing.assert_allclose(angular_error(heading, np.array([-1, 0, 1]) * np.pi / 2), 0, atol=1e-12)
        np.testing.assert_allclose(transition(np.diag([3, 2, 1, 0])), np.eye(4))


if __name__ == "__main__":
    unittest.main()
