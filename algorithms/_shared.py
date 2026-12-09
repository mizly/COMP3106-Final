def neighbors(maze, cell):
    size = maze["size"]
    # The solid border keeps these offsets inside the maze.
    return [
        neighbor for neighbor in (cell - size, cell + 1, cell + size, cell - 1)
        if maze["open"][neighbor]
    ]
