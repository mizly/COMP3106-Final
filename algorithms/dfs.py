from .local import LocalMaze

LABEL = "DFS walker"
DESCRIPTION = "Walks to unvisited neighbors and physically backtracks when a branch ends."


def run(maze):
    environment = LocalMaze(maze)
    cell = environment.start
    branch = [cell]
    visited = {cell}
    steps = [cell]
    while cell != environment.goal and len(steps) <= environment.limit:
        neighbor = next((n for _, n in environment.options[cell] if n not in visited), None)
        if neighbor is not None:
            branch.append(neighbor)
            visited.add(neighbor)
        elif len(branch) > 1:
            branch.pop()
        else:
            break
        cell = branch[-1]
        steps.append(cell)
    return {"steps": steps, "path": steps if cell == environment.goal else [], "trajectory": True}
