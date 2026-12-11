"""Every-visit on-policy Monte Carlo control with undiscounted returns."""

from .local import action_value

LABEL = "Monte Carlo (greedy baseline)"
DESCRIPTION = "A local policy trained on complete episode returns and replayed greedily."


def update(weights, episode, rate):
    total_return = 0.0
    for features, action, reward in reversed(episode):
        total_return += reward
        correction = rate * (total_return - action_value(weights, action, features))
        row = weights[action]
        for i, feature in enumerate(features):
            row[i] += correction * feature
