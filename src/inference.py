import random
from itertools import product
from collections import defaultdict

from src.simulator import (
    GRAPH,
    EDGE_PROB,
    SENSITIVITY,
    FALSE_POSITIVE_RATE,
    simulate_failure,
    observe_failure
)


def reachable(root, active):
    failed = {root}
    stack = [root]

    while stack:
        node = stack.pop()

        for downstream in active[node]:
            if downstream not in failed:
                failed.add(downstream)
                stack.append(downstream)

    return frozenset(failed)


def build_distributions():
    distributions = {
        root: defaultdict(float)
        for root in GRAPH
    }

    edges = list(EDGE_PROB)

    for mask in product([False, True], repeat=len(edges)):
        probability = 1.0
        active = {node: [] for node in GRAPH}

        for edge, enabled in zip(edges, mask):
            source, target = edge
            p = EDGE_PROB[edge]

            if enabled:
                probability *= p
                active[source].append(target)
            else:
                probability *= 1 - p

        for root in GRAPH:
            failed = reachable(root, active)
            distributions[root][failed] += probability

    return distributions


def observation_likelihood(observations, failed):
    likelihood = 1.0

    for node, observed in observations.items():
        if observed is None:
            continue

        p_alert = (
            SENSITIVITY
            if node in failed
            else FALSE_POSITIVE_RATE
        )

        likelihood *= p_alert if observed else 1 - p_alert

    return likelihood


def infer_states(observations, distributions):
    weights = {}
    prior = 1 / len(distributions)

    for root, states in distributions.items():
        for failed, probability in states.items():
            likelihood = observation_likelihood(
                observations, failed
            )

            weights[(root, failed)] = (
                prior * probability * likelihood
            )

    total = sum(weights.values())

    return {
        state: weight / total
        for state, weight in weights.items()
    }


def rank_roots(posterior):
    scores = {root: 0.0 for root in GRAPH}

    for (root, failed), probability in posterior.items():
        scores[root] += probability

    return sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True
    )


if __name__ == "__main__":
    rng = random.Random(42)

    true_root = "reference_data"
    affected = simulate_failure(true_root, rng)
    observations = observe_failure(affected, rng)

    distributions = build_distributions()
    posterior = infer_states(observations, distributions)
    ranking = rank_roots(posterior)

    print(f"Actual root cause: {true_root}\n")
    print("Root cause posterior probabilities:")

    for root, probability in ranking:
        print(f"{root:20s}: {probability:.2%}")

    print(f"\nPredicted root cause: {ranking[0][0]}")