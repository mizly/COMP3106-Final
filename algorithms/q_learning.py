"""One-step off-policy semi-gradient Q-learning."""

from .local import action_value, quadratic_choices

LABEL = "Q-learning (greedy baseline)"
DESCRIPTION = "The earlier linear Q-learning checkpoint, replayed greedily."


def update(weights, features, action, reward, next_features, next_options, rate, *,
           visits=None, visit_cost=0.0, current_penalty=0.0, discount=1.0):
    next_values = [action_value(weights, candidate, next_features) for candidate, _ in next_options]
    if visit_cost:
        next_values = quadratic_choices(next_options, visits, visit_cost, next_values)
    estimate = action_value(weights, action, features) - current_penalty
    correction = rate * (reward + discount * max(next_values, default=0.0) - estimate)
    row = weights[action]
    for i, feature in enumerate(features):
        row[i] += correction * feature
