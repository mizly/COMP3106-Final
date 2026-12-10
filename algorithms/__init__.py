from . import dfs, fly, monte_carlo, q_learning

STRATEGIES = {"dfs_walk": dfs, "fly": fly}
LEARNERS = ("monte_carlo", "q_learning")
EXPLORATION_BASELINES = {
    "q_learning_explore": "q_learning",
}
ALGORITHMS = {
    name: (strategy.LABEL, strategy.DESCRIPTION)
    for name, strategy in STRATEGIES.items() if name not in fly.ALGORITHMS
}
ALGORITHMS.update({
    "monte_carlo": (monte_carlo.LABEL, monte_carlo.DESCRIPTION),
    "q_learning": (q_learning.LABEL, q_learning.DESCRIPTION),
    "q_learning_explore": ("Q-learning + explore", "Q-learning uses local move counts to try less-used directions."),
})
ALGORITHMS.update(fly.ALGORITHMS)
ALGORITHMS["marker_only"] = ("Scent only", "Moves to a least-visited neighbor and breaks ties at random.")
