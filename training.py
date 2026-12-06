"""Transition-budgeted training for the three non-fly linear policies."""

from random import Random

from algorithms import monte_carlo, q_learning
from algorithms.local import ACTION_COUNT, FEATURE_COUNT, linear_choice, rollout


def train_rl(algorithm, environments, seed, budget, interval, rate, final_epsilon):
    random = Random(seed)
    weights = [[0.0] * FEATURE_COUNT for _ in range(ACTION_COUNT)]
    transitions = 0
    checkpoint = min(interval, budget)
    while transitions < budget:
        environment = random.choice(environments)
        cell = environment.start
        visits = {cell: 1}
        features = environment.features(cell, None, visits)
        episode = []
        for move in range(1, environment.limit + 1):
            epsilon = 1 - (1 - final_epsilon) * transitions / max(budget - 1, 1)
            options = environment.options[cell]
            if random.random() < epsilon:
                action, next_cell = random.choice(options)
            else:
                action, next_cell = linear_choice(weights, features, options)
            reward = environment.reward(cell, next_cell, visits)
            visits[next_cell] = visits.get(next_cell, 0) + 1
            done = next_cell == environment.goal or move == environment.limit
            next_features = None if done else environment.features(next_cell, action, visits)
            if algorithm == "q_learning":
                next_options = () if done else environment.options[next_cell]
                q_learning.update(weights, features, action, reward, next_features, next_options, rate)
            else:
                episode.append((features, action, reward))
                if done:
                    monte_carlo.update(weights, episode, rate)
            transitions += 1
            if transitions == checkpoint:
                yield transitions, weights
                checkpoint = min(checkpoint + interval, budget)
            if done or transitions == budget:
                break
            cell, features = next_cell, next_features


def train_evolution(environments, seed, budget, interval, mutation_sd=0.05):
    random = Random(seed)

    def mutate(weights):
        return [[weight + random.gauss(0, mutation_sd) for weight in row] for row in weights]

    best = [[0.0] * FEATURE_COUNT for _ in range(ACTION_COUNT)]
    candidates = [mutate(best) for _ in range(16)]
    transitions = 0
    checkpoint = interval
    while transitions < budget:
        batch = random.sample(environments, min(8, len(environments)))
        ranked = []
        for weights in candidates:
            total_reward = 0.0
            for environment in batch:
                if transitions == budget:
                    yield transitions, best
                    return
                trace = rollout(
                    environment,
                    lambda features, options: linear_choice(weights, features, options),
                    move_budget=budget - transitions,
                )
                steps = trace["steps"]
                transitions += len(steps) - 1
                if not trace["path"] and len(steps) - 1 < environment.limit:
                    yield transitions, best
                    return
                visits = {steps[0]: 1}
                for cell, next_cell in zip(steps, steps[1:]):
                    total_reward += environment.reward(cell, next_cell, visits)
                    visits[next_cell] = visits.get(next_cell, 0) + 1
            ranked.append((total_reward / len(batch), weights))

        parents = [weights for _, weights in sorted(ranked, key=lambda item: item[0], reverse=True)[:4]]
        best = parents[0]
        if transitions >= checkpoint or transitions == budget:
            yield transitions, best
            checkpoint = (transitions // interval + 1) * interval
        candidates = [best, *(mutate(random.choice(parents)) for _ in range(15))]
