"""Shared observations, dynamics, and playback for local maze agents."""

ACTION_COUNT = 4
FEATURE_COUNT = 13  # Bias plus walls, previous action, and neighboring visit counts.
VISIT_CAP = 3
QUADRATIC_VISIT_COST = 0.025
PREVIOUS_ACTION = {
    action: tuple(float(action == candidate) for candidate in range(ACTION_COUNT))
    for action in (*range(ACTION_COUNT), None)
}


class LocalMaze:
    def __init__(self, maze):
        self.start = maze["start"]
        self.goal = maze["goal"]
        size = maze["size"]
        self.size = size
        self.limit = 4 * sum(maze["open"])
        self.options = {}
        self.walls = {}
        for cell, is_open in enumerate(maze["open"]):
            if not is_open:
                continue
            adjacent = (cell - size, cell + 1, cell + size, cell - 1)
            self.walls[cell] = tuple(float(not maze["open"][n]) for n in adjacent)
            self.options[cell] = tuple((a, n) for a, n in enumerate(adjacent) if maze["open"][n])

    def features(self, cell, previous_action, visits):
        neighboring_visits = [0.0] * ACTION_COUNT
        for action, neighbor in self.options[cell]:
            neighboring_visits[action] = min(visits.get(neighbor, 0), VISIT_CAP) / VISIT_CAP
        return (
            1.0, *self.walls[cell],
            *PREVIOUS_ACTION[previous_action],
            *neighboring_visits,
        )

    def base_reward(self, next_cell):
        return 2 * (next_cell == self.goal) - 0.25 / self.limit

    def reward(self, next_cell, visits, visit_cost=0.0):
        if visit_cost:
            return self.base_reward(next_cell) - visit_penalty(visits, next_cell, visit_cost)
        return (
            2 * (next_cell == self.goal)
            - (0.25 + 0.10 * (next_cell in visits)) / self.limit
        )


def action_value(weights, action, features):
    return sum(weight * feature for weight, feature in zip(weights[action], features))


def linear_choice(weights, features, options):
    return max(options, key=lambda option: action_value(weights, option[0], features))


def least_visited(options, visits):
    minimum = min(visits.get(neighbor, 0) for _, neighbor in options)
    return tuple(option for option in options if visits.get(option[1], 0) == minimum)


def visit_penalty(visits, destination, coefficient):
    count = visits.get(destination, 0)
    return coefficient * count * count


def quadratic_choices(options, visits, coefficient, raw_scores):
    return [score - visit_penalty(visits, destination, coefficient)
            for (_, destination), score in zip(options, raw_scores)]


def visit_decision(options, action, raw_scores, scores, visits):
    values = [None] * ACTION_COUNT
    adjusted = [None] * ACTION_COUNT
    markers = [None] * ACTION_COUNT
    for (direction, destination), raw, score in zip(options, raw_scores, scores):
        values[direction] = float(raw)
        adjusted[direction] = float(score)
        markers[direction] = visits.get(destination, 0)
    greedy, _ = max(options, key=lambda option: values[option[0]])
    return {"action": action, "values": values, "adjusted_values": adjusted,
            "markers": markers, "explored": action != greedy}


def rollout(environment, choose, *, weights=None, utilities=False, move_budget=None, explore=False,
            visit_aware=False, visit_cost=0.0):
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
        if visit_cost:
            raw_scores = [action_value(weights, direction, features) for direction, _ in options]
            scores = quadratic_choices(options, visits, visit_cost, raw_scores)
            action, next_cell = options[max(range(len(options)), key=scores.__getitem__)]
        elif explore:
            attempts = attempts_by_cell.setdefault(cell, [0] * ACTION_COUNT)
            # Prefer untried moves, then the least-used moves once every exit has been tried.
            # The learned score breaks ties, including the first visit to each cell.
            action, next_cell = max(
                options, key=lambda option: (-attempts[option[0]], action_value(weights, option[0], features)),
            )
            attempts[action] += 1
        elif visit_aware:
            action, next_cell = choose(features, options, visits)
        else:
            action, next_cell = choose(features, options)
        if utilities and visit_cost:
            decisions.append(visit_decision(options, action, raw_scores, scores, visits))
        elif utilities:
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


def run_linear(maze, weights, *, utilities=False, explore=False, visit_cost=0.0):
    return rollout(
        LocalMaze(maze),
        lambda features, options: linear_choice(weights, features, options),
        weights=weights,
        utilities=utilities,
        explore=explore,
        visit_cost=visit_cost,
    )
