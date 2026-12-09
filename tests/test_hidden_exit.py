import unittest

from algorithms.local import FEATURE_COUNT, LocalMaze
from app import app
from benchmark import SCALING_SPLITS, maze_splits
from simulation import LARGER_MAZE_SIZES, TRAINING_MAZE_SIZES, generate_maze


class HiddenExitTest(unittest.TestCase):
    def test_larger_boards_are_available_through_the_api(self):
        with app.test_client() as client:
            for size in LARGER_MAZE_SIZES:
                with self.subTest(size=size):
                    response = client.get(f"/api/simulation?size={size}&algorithm=bfs")
                    self.assertEqual(response.status_code, 200)
                    result = response.get_json()
                    self.assertEqual(len(result["maze"]["open"]), size * size)
                    self.assertTrue(result["metrics"]["success"])

    def test_larger_layouts_are_separate_from_training_and_validation(self):
        splits = maze_splits(73107, mazes_per_size=250)
        for name in ("training", "validation"):
            self.assertEqual({settings["size"] for settings, _ in splits[name]}, set(TRAINING_MAZE_SIZES))
        for size, name in SCALING_SPLITS.items():
            with self.subTest(size=size):
                self.assertEqual(len(splits[name]), 250)
                self.assertEqual({settings["size"] for settings, _ in splits[name]}, {size})
                self.assertEqual(sum(settings["loops"] for settings, _ in splits[name]), 125)
        seeds = [settings["seed"] for rows in splits.values() for settings, _ in rows]
        self.assertEqual(len(set(seeds)), len(seeds))

    def test_seeded_exit_is_an_open_square_and_varies(self):
        mazes = [generate_maze(11, seed, True) for seed in range(12)]
        self.assertEqual(mazes, [generate_maze(11, seed, True) for seed in range(12)])
        self.assertGreater(len({maze["goal"] for maze in mazes}), 1)
        for maze in mazes:
            self.assertTrue(maze["open"][maze["goal"]])
            self.assertNotEqual(maze["goal"], maze["start"])

    def test_moving_exit_preserves_observations_and_nonterminal_rewards(self):
        maze = generate_maze(11, 42, True)
        open_cells = [cell for cell, is_open in enumerate(maze["open"]) if is_open and cell != maze["start"]]
        first_goal, second_goal = open_cells[:2]
        first = LocalMaze({**maze, "goal": first_goal})
        second = LocalMaze({**maze, "goal": second_goal})
        visits = {maze["start"]: 1, first_goal: 4}

        for cell, options in first.options.items():
            with self.subTest(cell=cell):
                self.assertEqual(options, second.options[cell])
                observation = first.features(cell, 1, visits)
                self.assertEqual(len(observation), FEATURE_COUNT)
                self.assertEqual(observation, second.features(cell, 1, visits))
                if cell not in (first_goal, second_goal):
                    self.assertEqual(first.reward(cell, visits), second.reward(cell, visits))

        self.assertAlmostEqual(first.reward(first_goal, visits) - second.reward(first_goal, visits), 2)
        self.assertAlmostEqual(second.reward(second_goal, visits) - first.reward(second_goal, visits), 2)
