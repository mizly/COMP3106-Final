from collections import deque

from ._shared import build_trace, neighbors

LABEL = "BFS"
DESCRIPTION = "Breadth-first search explores in order of distance from the start."


def run(maze):
    goal = maze["goal"]
    frontier = deque([(maze["start"], None)])
    parents = {}
    while frontier:
        cell, parent = frontier.popleft()
        if cell in parents:
            continue
        parents[cell] = parent
        if cell == goal:
            break
        frontier.extend(
            (neighbor, cell) for neighbor in neighbors(maze, cell) if neighbor not in parents
        )

    return build_trace(goal, parents, list(parents))
