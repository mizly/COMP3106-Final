"""Shared observations, dynamics, and playback for local maze agents."""

from collections import deque

from ._shared import neighbors

ACTION_COUNT = 4
FEATURE_COUNT = 15  # Bias plus the 14 observations.
VISIT_CAP = 3
PREVIOUS_ACTION = {
    action: tuple(float(action == candidate) for candidate in range(ACTION_COUNT))
    for action in (*range(ACTION_COUNT), None)
}


class LocalMaze:
    def __init__(self, maze, *, training=False):
        self.start = maze["start"]
        self.goal = maze["goal"]
        size = maze["size"]
        self.limit = 4 * sum(maze["open"])
        self.options = {}
        self.walls = {}
        self.goal_offset = {}
        goal_y, goal_x = divmod(self.goal, size)
        for cell, is_open in enumerate(maze["open"]):
            if not is_open:
                continue
            adjacent = (cell - size, cell + 1, cell + size, cell - 1)
            self.walls[cell] = tuple(float(not maze["open"][n]) for n in adjacent)
            self.options[cell] = tuple((a, n) for a, n in enumerate(adjacent) if maze["open"][n])
            y, x = divmod(cell, size)
            # Signed offsets encode both goal direction and relative distance.
            self.goal_offset[cell] = ((goal_y - y) / (size - 1), (goal_x - x) / (size - 1))

        if training:
            self.distances = {self.goal: 0}
            frontier = deque([self.goal])
            while frontier:
                cell = frontier.popleft()
                for neighbor in neighbors(maze, cell):
                    if neighbor not in self.distances:
                        self.distances[neighbor] = self.distances[cell] + 1
                        frontier.append(neighbor)
            self.initial_distance = max(1, self.distances[self.start])

    def features(self, cell, previous_action, visits):
        neighboring_visits = [0.0] * ACTION_COUNT
        for action, neighbor in self.options[cell]:
            neighboring_visits[action] = min(visits.get(neighbor, 0), VISIT_CAP) / VISIT_CAP
        return (
            1.0, *self.walls[cell], *self.goal_offset[cell],
            *PREVIOUS_ACTION[previous_action],
            *neighboring_visits,
        )

    def reward(self, cell, next_cell, visits):
        return (
            2 * (next_cell == self.goal)
            + (self.distances[cell] - self.distances[next_cell]) / self.initial_distance
            - (0.25 + 0.10 * (next_cell in visits)) / self.limit
        )


def action_value(weights, action, features):
    return sum(weight * feature for weight, feature in zip(weights[action], features))


def linear_choice(weights, features, options):
    return max(options, key=lambda option: action_value(weights, option[0], features))


def greedy_choice(features, options):
    dy, dx = features[5:7]
    scores = (dy < 0, dx > 0, dy > 0, dx < 0)
    return max(options, key=lambda option: scores[option[0]])


def rollout(environment, choose, *, weights=None, utilities=False, move_budget=None, explore=False):
    cell = environment.start
    goal = environment.goal
    previous = None
    visits = {cell: 1}
    steps = [cell]
    decisions = []
    attempts_by_cell = {}
    limit = environment.limit if move_budget is None else min(environment.limit, move_budget)

    while cell != goal and len(steps) <= limit:
        options = environment.options[cell]
        if not options:
            break
        features = environment.features(cell, previous, visits)
        if explore:
            attempts = attempts_by_cell.setdefault(cell, [0] * ACTION_COUNT)
            # Prefer untried moves, then the least-used moves once every exit has been tried.
            # The learned score breaks ties, including the first visit to each cell.
            action, next_cell = max(
                options, key=lambda option: (-attempts[option[0]], action_value(weights, option[0], features)),
            )
            attempts[action] += 1
        else:
            action, next_cell = choose(features, options)
        if utilities:
            values = [None] * ACTION_COUNT
            for valid_action, _ in options:
                values[valid_action] = action_value(weights, valid_action, features)
            decision = {"action": action, "values": values}
            if explore:
                greedy_action = max(options, key=lambda option: values[option[0]])[0]
                decision["explored"] = action != greedy_action
            decisions.append(decision)
        cell, previous = next_cell, action
        visits[cell] = visits.get(cell, 0) + 1
        steps.append(cell)

    result = {"steps": steps, "path": steps if cell == goal else [], "trajectory": True}
    if utilities:
        result["decisions"] = decisions
    return result


def run_linear(maze, weights, *, utilities=False, explore=False):
    return rollout(
        LocalMaze(maze),
        lambda features, options: linear_choice(weights, features, options),
        weights=weights,
        utilities=utilities,
        explore=explore,
    )
