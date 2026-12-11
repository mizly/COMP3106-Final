"""Online active ADP with optimism for untried actions in deterministic mazes."""

from collections import deque

from .local import LocalMaze

LABEL = "ADP + explore"
DESCRIPTION = "Learns a map from traversed moves and plans toward promising untried actions."
OPTIMISTIC_VALUE = 2.0
EXPLORE_THRESHOLD = 1
DISCOUNT = 0.99


def optimistic_action(cell, tried, untried):
    # Before finding the exit, all observed rewards are the same negative step cost.
    # With discounting, the optimistic Bellman value decreases strictly with the
    # number of known transitions to an untried action. Find the closest one.
    pending = deque([(cell, None)])
    seen = {cell}
    while pending:
        state, first = pending.popleft()
        if untried[state]:
            return untried[state][0] if first is None else first
        for action, destination in tried[state]:
            if destination not in seen:
                seen.add(destination)
                pending.append((destination, (action, destination) if first is None else first))
    raise RuntimeError("No reachable untried action in the observed maze.")


def run(maze):
    environment = LocalMaze(maze)
    cell = environment.start
    steps = [cell]
    tried = {cell: []}
    untried = {cell: list(environment.options[cell])}
    for _ in range(environment.limit):
        option = optimistic_action(cell, tried, untried)
        if option in untried[cell]:
            untried[cell].remove(option)
            tried[cell].append(option)
            tried[cell].sort()
        cell = option[1]
        steps.append(cell)
        if cell == environment.goal:
            break
        if cell not in tried:
            tried[cell] = []
            untried[cell] = list(environment.options[cell])
    return {"steps": steps, "path": steps if cell == environment.goal else [], "trajectory": True}
