import random
from collections import deque


GRAPH = {
    "order_intake": ["risk_checks"],
    "reference_data": ["risk_checks", "trade_capture"],
    "risk_checks": ["trade_capture"],
    "trade_capture": ["confirmation", "reconciliation"],
    "confirmation": ["settlement"],
    "reconciliation": ["settlement"],
    "settlement": []
}


EDGE_PROB = {
    ("order_intake", "risk_checks"): 0.85,
    ("reference_data", "risk_checks"): 0.80,
    ("reference_data", "trade_capture"): 0.60,
    ("risk_checks", "trade_capture"): 0.70,
    ("trade_capture", "confirmation"): 0.70,
    ("trade_capture", "reconciliation"): 0.80,
    ("confirmation", "settlement"): 0.80,
    ("reconciliation", "settlement"): 0.90
}


MISSING_RATE = 0.15
SENSITIVITY = 0.85
FALSE_POSITIVE_RATE = 0.05


def propagate_failure(root):
    affected = {root: 0}
    queue = deque([root])

    while queue:
        node = queue.popleft()

        for downstream in GRAPH[node]:
            if downstream not in affected:
                affected[downstream] = affected[node] + 1
                queue.append(downstream)

    return affected


def simulate_failure(root, rng):
    affected = {root: 0}
    queue = deque([root])

    while queue:
        node = queue.popleft()

        for downstream in GRAPH[node]:
            if downstream in affected:
                continue

            if rng.random() < EDGE_PROB[(node, downstream)]:
                affected[downstream] = affected[node] + 1
                queue.append(downstream)

    return affected


def observe_failure(affected, rng):
    observations = {}

    for node in GRAPH:
        if rng.random() < MISSING_RATE:
            observations[node] = None

        elif node in affected:
            observations[node] = rng.random() < SENSITIVITY

        else:
            observations[node] = rng.random() < FALSE_POSITIVE_RATE

    return observations


if __name__ == "__main__":
    rng = random.Random(42)

    root = "reference_data"

    affected = simulate_failure(root, rng)
    observations = observe_failure(affected, rng)

    print(f"True root cause: {root}\n")

    print(f"{'System':20s} {'Actual state':15s} Observation")
    print("-" * 55)

    for node in GRAPH:
        actual = "FAILED" if node in affected else "HEALTHY"

        observed = observations[node]

        if observed is None:
            status = "UNKNOWN"
        elif observed:
            status = "ALERT"
        else:
            status = "NO ALERT"

        print(f"{node:20s} {actual:15s} {status}")