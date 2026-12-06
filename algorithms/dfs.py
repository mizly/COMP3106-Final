from ._shared import build_trace, neighbors

LABEL = "DFS"
DESCRIPTION = "Depth-first search follows one branch before backtracking."


def run(maze):
    goal = maze["goal"]
    frontier = [(maze["start"], None)]
    parents = {}
    while frontier:
        cell, parent = frontier.pop()
        if cell in parents:
            continue
        parents[cell] = parent
        if cell == goal:
            break
        frontier.extend(
            (neighbor, cell) for neighbor in reversed(neighbors(maze, cell)) if neighbor not in parents
        )

    return build_trace(goal, parents, list(parents))
