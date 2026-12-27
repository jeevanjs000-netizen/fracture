import random

from src.simulator import (
    simulate_failure,
    observe_failure
)

from src.inference import (
    build_distributions,
    infer_states,
    rank_roots
)


# System: (disruption cost/hour, repair hours, repair cost)

SYSTEMS = {
    "order_intake": (60, 2.0, 80),
    "reference_data": (45, 4.0, 150),
    "risk_checks": (120, 1.5, 100),
    "trade_capture": (160, 2.5, 130),
    "confirmation": (70, 1.0, 60),
    "reconciliation": (100, 1.25, 80),
    "settlement": (200, 0.75, 90)
}


HORIZON = 8
BUDGET = 200


def state_loss(root, failed, action, horizon=HORIZON):
    total_rate = sum(
        SYSTEMS[node][0] for node in failed
    )

    loss = total_rate * horizon

    if action is None:
        return loss

    rate, repair_time, repair_cost = SYSTEMS[action]

    if action == root:
        recovered_rate = total_rate

    elif action in failed:
        recovered_rate = rate

    else:
        recovered_rate = 0

    remaining_time = max(0, horizon - repair_time)

    return (
        loss
        + repair_cost
        - recovered_rate * remaining_time
    )


def rank_interventions(
    posterior,
    horizon=HORIZON,
    budget=BUDGET
):
    actions = [None]

    for node, (_, repair_time, repair_cost) in SYSTEMS.items():
        if repair_cost <= budget and repair_time <= horizon:
            actions.append(node)

    results = []

    for action in actions:
        expected_loss = sum(
            probability * state_loss(
                root, failed, action, horizon
            )
            for (root, failed), probability in posterior.items()
        )

        results.append((action, expected_loss))

    return sorted(results, key=lambda item: item[1])


if __name__ == "__main__":
    rng = random.Random(42)

    affected = simulate_failure("reference_data", rng)
    observations = observe_failure(affected, rng)

    distributions = build_distributions()
    posterior = infer_states(observations, distributions)

    root_ranking = rank_roots(posterior)
    interventions = rank_interventions(posterior)

    print(f"Most likely root: {root_ranking[0][0]}")
    print("\nExpected intervention losses:")

    for action, loss in interventions:
        name = action if action is not None else "no_action"
        print(f"{name:20s}: {loss:.2f}")

    best_action, best_loss = interventions[0]

    print(f"\nOptimal intervention: {best_action}")
    print(f"Minimum expected loss: {best_loss:.2f}")