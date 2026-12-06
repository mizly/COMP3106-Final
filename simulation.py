from collections import deque
from math import ceil

DIRECTIONS = ((0, -1), (1, 0), (0, 1), (-1, 0))
UINT32_MASK = 2**32 - 1
ALGORITHMS = {
    "bfs": ("BFS", "Breadth-first search explores in order of distance from the start."),
    "dfs": ("DFS", "Depth-first search follows one branch before backtracking."),
    "astar": ("A*", "A* prioritizes the lowest cost using Manhattan distance to the goal."),
    "fly": ("Fly", "The fly favors moving straight into unvisited passages and backtracks at dead ends."),
}


def seeded_random(seed):
    # Mulberry32 preserves the maze layouts produced by the original JavaScript app.
    state = seed
    while True:
        state = (state + 0x6D2B79F5) & UINT32_MASK
        value = ((state ^ (state >> 15)) * (state | 1)) & UINT32_MASK
        value ^= (value + (value ^ (value >> 7)) * (value | 61)) & UINT32_MASK
        yield (value ^ (value >> 14)) / (UINT32_MASK + 1)


def generate_maze(size, seed, loops):
    random = seeded_random(seed)
    passages = [False] * (size * size)
    start = size + 1
    goal = size * (size - 2) + size - 2
    stack = [start]
    passages[start] = True

    while stack:
        cell = stack[-1]
        y, x = divmod(cell, size)
        choices = []
        for dx, dy in DIRECTIONS:
            next_x = x + dx * 2
            next_y = y + dy * 2
            if 0 < next_x < size - 1 and 0 < next_y < size - 1:
                neighbor = next_y * size + next_x
                if not passages[neighbor]:
                    choices.append((cell + dy * size + dx, neighbor))

        if choices:
            wall, neighbor = choices[int(next(random) * len(choices))]
            passages[wall] = passages[neighbor] = True
            stack.append(neighbor)
        else:
            stack.pop()

    if loops:
        walls = [
            y * size + x
            for y in range(1, size - 1)
            for x in range(1, size - 1)
            if x % 2 != y % 2 and not passages[y * size + x]
        ]
        for _ in range(ceil(len(walls) * 0.16)):
            index = int(next(random) * len(walls))
            passages[walls[index]] = True
            walls[index] = walls[-1]
            walls.pop()

    return {"size": size, "open": passages, "start": start, "goal": goal}


def neighbors(maze, cell):
    size = maze["size"]
    # The solid border keeps these offsets inside the maze.
    return [
        neighbor for neighbor in (cell - size, cell + 1, cell + size, cell - 1)
        if maze["open"][neighbor]
    ]


def uninformed_search(maze, depth_first):
    frontier = deque([(maze["start"], None)])
    take = frontier.pop if depth_first else frontier.popleft
    parents = {}
    while frontier:
        cell, parent = take()
        if cell in parents:
            continue
        parents[cell] = parent
        if cell == maze["goal"]:
            break
        adjacent = neighbors(maze, cell)
        if depth_first:
            adjacent.reverse()
        frontier.extend((neighbor, cell) for neighbor in adjacent if neighbor not in parents)

    return parents, list(parents)


def a_star(maze):
    start, goal, size = maze["start"], maze["goal"], maze["size"]
    goal_y, goal_x = divmod(goal, size)

    def priority(cell):
        y, x = divmod(cell, size)
        remaining = abs(x - goal_x) + abs(y - goal_y)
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

    return parents, steps


def simulate_fly(maze):
    """Walk neighboring cells using a heading and memory of visited passages."""
    start, goal = maze["start"], maze["goal"]
    route = [start]
    steps = [start]
    visited = {start}
    heading = 1  # The fly starts facing east.

    while route:
        cell = route[-1]
        if cell == goal:
            return {"steps": steps, "path": route}

        unexplored = [neighbor for neighbor in neighbors(maze, cell) if neighbor not in visited]
        if unexplored:
            forward = cell + heading
            next_cell = forward if forward in unexplored else unexplored[0]
            visited.add(next_cell)
            route.append(next_cell)
        else:
            route.pop()
            if not route:
                break
            next_cell = route[-1]

        heading = next_cell - cell
        steps.append(next_cell)

    return {"steps": steps, "path": []}


def simulate(maze, algorithm):
    if algorithm == "fly":
        return simulate_fly(maze)
    if algorithm == "astar":
        parents, steps = a_star(maze)
    else:
        parents, steps = uninformed_search(maze, depth_first=algorithm == "dfs")

    path = []
    if maze["goal"] in parents:
        cell = maze["goal"]
        while cell is not None:
            path.append(cell)
            cell = parents[cell]
        path.reverse()
    return {"steps": steps, "path": path}
