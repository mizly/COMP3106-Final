"""One-step off-policy semi-gradient Q-learning."""

from .local import action_value

LABEL = "Q-learning"
DESCRIPTION = "A trained local policy that learns from individual moves."


def update(weights, features, action, reward, next_features, next_options, rate):
    next_value = max(
        (action_value(weights, candidate, next_features) for candidate, _ in next_options),
        default=0.0,
    )
    correction = rate * (reward + next_value - action_value(weights, action, features))
    row = weights[action]
    for i, feature in enumerate(features):
        row[i] += correction * feature
