import unittest
from unittest.mock import patch

from algorithms import ALGORITHMS
from algorithms.local import FEATURE_COUNT, LocalMaze
from app import app
from benchmark import SCALING_SPLITS, maze_splits, select_checkpoint
from metrics import timed_simulation
from simulation import LARGER_MAZE_SIZES, TRAINING_MAZE_SIZES, generate_maze


class HiddenExitTest(unittest.TestCase):
    def test_simulator_offers_six_agents(self):
        expected = {"dfs_walk", "q_learning", "q_learning_explore", "monte_carlo", "fly", "fly_rewired"}
        self.assertEqual(set(ALGORITHMS), expected)
        with app.test_client() as client:
            for algorithm in expected:
                with self.subTest(algorithm=algorithm):
                    response = client.get(f"/api/simulation?size=11&algorithm={algorithm}")
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.get_json()["settings"]["algorithm"], algorithm)

    def test_joint_training_keeps_initial_score_without_selecting_it(self):
        with patch("benchmark.simulate", side_effect=[
            {"path": [0, 1], "steps": [0, 1]},
            {"path": [0, 2, 1], "steps": [0, 2, 1]},
        ]):
            run = select_checkpoint(
                "fly", iter([(0, "initial"), (10, "trained")]), [({}, {})], 0, require_trained=True,
            )
        self.assertEqual(run["checkpoint"]["weights"], "trained")
        self.assertEqual([point["transitions"] for point in run["curve"]], [0, 10])

    def test_all_sizes_protocol_balances_each_split(self):
        splits = maze_splits(73109, all_sizes=True)
        sizes = TRAINING_MAZE_SIZES + LARGER_MAZE_SIZES
        self.assertNotIn("test_ood", splits)
        self.assertNotIn("test_id", splits)
        for name, count in (("training", 12), ("validation", 4)):
            for size in sizes:
                matched = [row for row, _ in splits[name] if row["size"] == size]
                self.assertEqual(len(matched), count)
                self.assertEqual(sum(row["loops"] for row in matched), count // 2)
        for size in sizes:
            self.assertEqual(len(splits[f"test_{size}"]), 50)

    def test_larger_boards_are_available_through_the_api(self):
        with app.test_client() as client:
            for size in LARGER_MAZE_SIZES:
                with self.subTest(size=size):
                    response = client.get(f"/api/simulation?size={size}&algorithm=dfs_walk")
                    self.assertEqual(response.status_code, 200)
                    result = response.get_json()
                    self.assertEqual(len(result["maze"]["open"]), size * size)
                    self.assertTrue(result["metrics"]["success"])

    def test_custom_maze_sizes_are_available_within_slider_bounds(self):
        with app.test_client() as client:
            for size in (12, 23, 100):
                with self.subTest(size=size):
                    response = client.get(f"/api/simulation?size={size}")
                    self.assertEqual(response.status_code, 200)
                    result = response.get_json()
                    self.assertEqual(result["settings"]["size"], size)
                    self.assertEqual(len(result["maze"]["open"]), size * size)
                    self.assertTrue(result["metrics"]["success"])
            for size in (10, 102, "21.5"):
                with self.subTest(size=size):
                    self.assertEqual(client.get(f"/api/simulation?size={size}").status_code, 400)

    def test_dfs_walker_counts_backtracking_in_efficiency(self):
        maze = {"size": 5, "open": [i in {6, 7, 8, 11} for i in range(25)], "start": 6, "goal": 11}
        trace, metrics = timed_simulation(maze, "dfs_walk")
        self.assertEqual(trace["steps"], [6, 7, 8, 7, 6, 11])
        self.assertTrue(metrics["success"])
        self.assertEqual(metrics["moves"], 5)
        self.assertEqual(metrics["shortest_moves"], 1)
        self.assertEqual(metrics["efficiency"], 0.2)
        self.assertEqual(metrics["revisit_rate"], 0.4)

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
