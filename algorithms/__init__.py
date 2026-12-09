from . import bfs, dfs, fly, monte_carlo, q_learning

STRATEGIES = {"bfs": bfs, "dfs": dfs, "fly": fly}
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
    "monte_carlo": (monte_carlo.LABEL, monte_carlo.DESCRIPTION),
    "q_learning": (q_learning.LABEL, q_learning.DESCRIPTION),
    "evolved_linear": ("Evolved linear", "A local linear policy trained through selection and mutation."),
    "q_learning_explore": ("Q-learning + explore", "Q-learning uses local move counts to try less-used directions."),
    "evolved_linear_explore": ("Evolved linear + explore", "The evolved policy uses local move counts to try less-used directions."),
})
ALGORITHMS.update(fly.ALGORITHMS)
