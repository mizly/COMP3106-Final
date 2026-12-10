import unittest
from unittest.mock import patch

from algorithms import ALGORITHMS, fly
from algorithms.local import FEATURE_COUNT, LocalMaze
from app import app
from benchmark import SCALING_SPLITS, maze_splits, select_checkpoint
from metrics import route_efficiency, timed_simulation
from simulation import LARGER_MAZE_SIZES, TRAINING_MAZE_SIZES, generate_maze, simulate


class HiddenExitTest(unittest.TestCase):
    def test_simulator_offers_each_agent_in_the_picker_and_api(self):
        expected = {
            "dfs_walk", "q_learning", "q_learning_explore", "monte_carlo", "marker_only",
            "fly", "fly_rewired", "fly_no_markers", "fly_rewired_no_markers",
        }
        self.assertEqual(set(ALGORITHMS), expected)
        with app.test_client() as client:
            picker = client.get("/").get_data(as_text=True)
            for algorithm in expected:
                with self.subTest(algorithm=algorithm):
                    self.assertIn(f'name="algorithm" value="{algorithm}"', picker)
                    response = client.get(f"/api/simulation?size=11&algorithm={algorithm}")
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.get_json()["settings"]["algorithm"], algorithm)

    def test_scent_only_uses_seeded_least_visited_moves(self):
        with app.test_client() as client:
            url = "/api/simulation?size=21&seed=6&loops=true&algorithm=marker_only"
            result = client.get(url).get_json()
            trace = result["trace"]
            self.assertEqual(client.get(url).get_json()["trace"], trace)
        maze = LocalMaze(result["maze"])
        visits = {maze.start: 1}
        steps = trace["steps"]
        decisions = trace["decisions"]
        self.assertEqual(len(decisions), len(steps) - 1)
        self.assertEqual(simulate(result["maze"], "marker_only", seed=6)["steps"], steps)
        self.assertEqual({decision["tied"] for decision in decisions}, {False, True})
        for current, destination, decision in zip(steps, steps[1:], decisions):
            neighbors = dict(maze.options[current])
            expected = [visits.get(neighbors[direction], 0) if direction in neighbors else None
                        for direction in range(4)]
            legal_counts = [count for count in expected if count is not None]
            self.assertEqual(decision["markers"], expected)
            self.assertEqual(neighbors[decision["action"]], destination)
            self.assertEqual(expected[decision["action"]], min(legal_counts))
            self.assertEqual(decision["tied"], legal_counts.count(min(legal_counts)) > 1)
            visits[destination] = visits.get(destination, 0) + 1

    def test_markers_off_replays_the_same_fly_checkpoint_without_filtering_moves(self):
        with app.test_client() as client:
            for algorithm in ("fly", "fly_rewired"):
                with self.subTest(algorithm=algorithm):
                    without_markers = f"{algorithm}_no_markers"
                    marked = fly.web_policy(algorithm)
                    unmarked = fly.web_policy(without_markers)
                    self.assertTrue(marked.visit_markers)
                    self.assertFalse(unmarked.visit_markers)
                    self.assertIs(unmarked.recurrent, marked.recurrent)
                    self.assertIs(unmarked.readout, marked.readout)

                    url = "/api/simulation?size=21&seed=6&loops=true&algorithm="
                    marked_trace = client.get(url + algorithm).get_json()["trace"]
                    unmarked_trace = client.get(url + without_markers).get_json()["trace"]
                    self.assertEqual(unmarked_trace["activity_labels"], marked_trace["activity_labels"])
                    self.assertEqual(unmarked_trace["decisions"][0]["values"], marked_trace["decisions"][0]["values"])
                    self.assertNotEqual(unmarked_trace["steps"], marked_trace["steps"])
                    for decision in unmarked_trace["decisions"]:
                        scores = [score for score in decision["values"] if score is not None]
                        self.assertEqual(decision["values"][decision["action"]], max(scores))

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
        self.assertAlmostEqual(metrics["efficiency"], 0.3832242933)
        self.assertEqual(metrics["revisit_rate"], 0.4)

    def test_log_efficiency_keeps_endpoints_and_softens_long_detours(self):
        self.assertEqual(route_efficiency(False, 1000, 1), 0.0)
        self.assertEqual(route_efficiency(True, 0, 0), 1.0)
        self.assertEqual(route_efficiency(True, 30, 30), 1.0)
        self.assertAlmostEqual(route_efficiency(True, 1000, 1), 0.1264581369)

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
