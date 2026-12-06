def neighbors(maze, cell):
    size = maze["size"]
    # The solid border keeps these offsets inside the maze.
    return [
        neighbor for neighbor in (cell - size, cell + 1, cell + size, cell - 1)
        if maze["open"][neighbor]
    ]


def build_trace(goal, parents, steps):
    path = []
    if goal in parents:
        cell = goal
        while cell is not None:
            path.append(cell)
            cell = parents[cell]
        path.reverse()
    return {"steps": steps, "path": path}
