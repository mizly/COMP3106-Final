from . import astar

LABEL = "Fly"
DESCRIPTION = "Fly currently uses the A* search strategy."


def run(maze):
    return astar.run(maze)
