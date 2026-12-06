from . import astar, bfs, dfs, fly

STRATEGIES = {"bfs": bfs, "dfs": dfs, "astar": astar, "fly": fly}
ALGORITHMS = {
    name: (strategy.LABEL, strategy.DESCRIPTION)
    for name, strategy in STRATEGIES.items()
}
