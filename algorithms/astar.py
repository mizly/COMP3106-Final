from math import hypot

from ._shared import build_trace, neighbors

LABEL = "A*"
DESCRIPTION = "A* prioritizes the lowest cost using Manhattan distance to the goal."


def run(maze, *, euclidean=False):
    start, goal, size = maze["start"], maze["goal"], maze["size"]
    goal_y, goal_x = divmod(goal, size)

    def priority(cell):
        y, x = divmod(cell, size)
        dx, dy = x - goal_x, y - goal_y
        remaining = hypot(dx, dy) if euclidean else abs(dx) + abs(dy)
        return costs[cell] + remaining, remaining

    frontier = {start: None}
    costs = {start: 0}
    parents = {start: None}
    steps = []
    while frontier:
        cell = min(frontier, key=priority)
        del frontier[cell]
        steps.append(cell)
        if cell == goal:
            break
        next_cost = costs[cell] + 1
        for neighbor in neighbors(maze, cell):
            if next_cost < costs.get(neighbor, float("inf")):
                costs[neighbor] = next_cost
                parents[neighbor] = cell
                frontier[neighbor] = None

    return build_trace(goal, parents, steps)
