from . import astar, bfs, dfs, fly, monte_carlo, q_learning

STRATEGIES = {"bfs": bfs, "dfs": dfs, "astar": astar, "fly": fly}
LEARNERS = ("monte_carlo", "q_learning", "evolved_linear")
EXPLORATION_BASELINES = {
    "q_learning_explore": "q_learning",
    "evolved_linear_explore": "evolved_linear",
}
ALGORITHMS = {
    name: (strategy.LABEL, strategy.DESCRIPTION)
    for name, strategy in STRATEGIES.items()
}
ALGORITHMS.update({
    "astar_euclidean": ("A* Euclidean", "A* uses straight-line distance to the goal."),
    "random_local": ("Random", "Chooses a random valid move."),
    "greedy_local": ("Greedy", "Chooses a valid move that brings it closest to the goal."),
    "monte_carlo": (monte_carlo.LABEL, monte_carlo.DESCRIPTION),
    "q_learning": (q_learning.LABEL, q_learning.DESCRIPTION),
    "evolved_linear": ("Evolved linear", "A local linear policy trained through selection and mutation."),
    "q_learning_explore": ("Q-learning + explore", "Q-learning uses local move counts to try less-used exits."),
    "evolved_linear_explore": ("Evolved linear + explore", "The evolved policy uses local move counts to try less-used exits."),
})
