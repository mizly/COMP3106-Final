"""Transition-budgeted training for maze policies."""

from random import Random

import numpy as np

from algorithms import monte_carlo, q_learning
from algorithms.local import (ACTION_COUNT, FEATURE_COUNT, action_value, linear_choice,
                              quadratic_choices, rollout, visit_penalty)


def train_rl(algorithm, environments, seed, budget, interval, rate, final_epsilon, *,
             visit_cost=0.0, discount=1.0, initial_epsilon=1.0):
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
            epsilon = initial_epsilon - (initial_epsilon - final_epsilon) * transitions / max(budget - 1, 1)
            options = environment.options[cell]
            if random.random() < epsilon:
                action, next_cell = random.choice(options)
            elif visit_cost:
                raw_scores = (action_value(weights, direction, features) for direction, _ in options)
                scores = quadratic_choices(options, visits, visit_cost, raw_scores)
                action, next_cell = options[max(range(len(options)), key=scores.__getitem__)]
            else:
                action, next_cell = linear_choice(weights, features, options)
            current_penalty = visit_penalty(visits, next_cell, visit_cost)
            reward = environment.reward(next_cell, visits, visit_cost)
            visits[next_cell] = visits.get(next_cell, 0) + 1
            done = next_cell == environment.goal or move == environment.limit
            next_features = None if done else environment.features(next_cell, action, visits)
            if algorithm == "q_learning":
                next_options = () if done else environment.options[next_cell]
                q_learning.update(
                    weights, features, action, reward, next_features, next_options, rate,
                    visits=visits, visit_cost=visit_cost, current_penalty=current_penalty, discount=discount,
                )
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


def train_fly_evolution(policy, environments, seed, budget, interval, mutation_sd=0.05, *, balance_sizes=False):
    rng = np.random.default_rng(seed % 2**64)

    def mutate(readout):
        return readout + rng.normal(0, mutation_sd, readout.shape).astype(np.float32)

    for transitions, readout in evolve(
        environments, seed, budget, interval, policy.readout, mutate,
        lambda readout: policy.with_readout(readout).controller()[0],
        balance_sizes=balance_sizes, visit_cost=policy.visit_cost if policy.visit_markers else 0.0,
    ):
        yield transitions, policy.with_readout(readout)


def evolve(environments, seed, budget, interval, initial, mutate, controller, *, balance_sizes=False,
           visit_cost=0.0):
    random = Random(seed)
    best = initial
    candidates = [best, *(mutate(best) for _ in range(15))]
    transitions = 0
    checkpoint = interval
    by_size = {}
    if balance_sizes:
        for environment in environments:
            by_size.setdefault(environment.size, []).append(environment)
    while transitions < budget:
        if balance_sizes:
            batch = [random.choice(group) for group in by_size.values()]
        else:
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
                    controller(weights),
                    move_budget=budget - transitions,
                    visit_aware=True,
                )
                steps = trace["steps"]
                transitions += len(steps) - 1
                if not trace["path"] and len(steps) - 1 < environment.limit:
                    yield transitions, best
                    return
                visits = {steps[0]: 1}
                for next_cell in steps[1:]:
                    total_reward += environment.reward(next_cell, visits, visit_cost)
                    visits[next_cell] = visits.get(next_cell, 0) + 1
            ranked.append((total_reward / len(batch), weights))

        parents = [weights for _, weights in sorted(ranked, key=lambda item: item[0], reverse=True)[:4]]
        best = parents[0]
        if transitions >= checkpoint or transitions == budget:
            yield transitions, best
            checkpoint = (transitions // interval + 1) * interval
        candidates = [best, *(mutate(random.choice(parents)) for _ in range(15))]
