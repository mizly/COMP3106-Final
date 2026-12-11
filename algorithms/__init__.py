from . import adp, dfs, fly, monte_carlo, q_learning

STRATEGIES = {"dfs_walk": dfs, "adp_explore": adp, "fly": fly}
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
    "q_learning_explore": ("Q-learning + explore", "Q-learning trained with a quadratic cost for revisits."),
})
ALGORITHMS.update(fly.ALGORITHMS)
