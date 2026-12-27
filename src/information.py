import random

from src.simulator import (
    GRAPH,
    simulate_failure,
    observe_failure
)

from src.inference import (
    build_distributions,
    infer_states
)

from src.intervention import (
    SYSTEMS,
    HORIZON,
    BUDGET,
    rank_interventions
)


TEST_COST = 15
TEST_TIME = 0.25
TEST_SENSITIVITY = 0.95
TEST_SPECIFICITY = 0.95


def update_after_test(posterior, node, positive):
    weights = {}

    for (root, failed), probability in posterior.items():
        if node in failed:
            p_positive = TEST_SENSITIVITY
        else:
            p_positive = 1 - TEST_SPECIFICITY

        likelihood = (
            p_positive if positive
            else 1 - p_positive
        )

        weights[(root, failed)] = probability * likelihood

    outcome_probability = sum(weights.values())

    updated = {
        state: weight / outcome_probability
        for state, weight in weights.items()
    }

    return outcome_probability, updated


def rank_investigations(
    posterior,
    horizon=HORIZON,
    budget=BUDGET
):
    if horizon <= TEST_TIME or budget < TEST_COST:
        return []

    expected_rate = sum(
        probability * sum(
            SYSTEMS[node][0] for node in failed
        )
        for (root, failed), probability in posterior.items()
    )

    delay_loss = expected_rate * TEST_TIME

    results = []

    for node in GRAPH:
        expected_loss = TEST_COST + delay_loss
        branches = {}

        for positive in [True, False]:
            probability, updated = update_after_test(
                posterior, node, positive
            )

            action, loss = rank_interventions(
                updated,
                horizon=horizon - TEST_TIME,
                budget=budget - TEST_COST
            )[0]

            expected_loss += probability * loss

            branches[positive] = {
                "probability": probability,
                "action": action,
                "expected_loss": loss
            }

        results.append((
            node,
            expected_loss,
            branches
        ))

    return sorted(
        results,
        key=lambda item: item[1]
    )


if __name__ == "__main__":
    rng = random.Random(42)

    affected = simulate_failure("reference_data", rng)
    observations = observe_failure(affected, rng)

    distributions = build_distributions()
    posterior = infer_states(observations, distributions)

    immediate_action, immediate_loss = (
        rank_interventions(posterior)[0]
    )

    investigations = rank_investigations(posterior)

    print(f"Best immediate action: {immediate_action}")
    print(f"Immediate expected loss: {immediate_loss:.2f}")

    print("\nInvestigation rankings:")

    for node, loss, _ in investigations:
        print(f"{node:20s}: {loss:.2f}")

    best_node, best_loss, branches = investigations[0]

    net_value = immediate_loss - best_loss

    print(f"\nBest investigation: {best_node}")
    print(f"Expected loss after investigation: {best_loss:.2f}")
    print(f"Net value of information: {net_value:.2f}")

    if net_value > 0:
        print("\nRecommendation: INVESTIGATE FIRST")

        for positive, branch in branches.items():
            outcome = "POSITIVE" if positive else "NEGATIVE"

            print(
                f"{outcome} result "
                f"({branch['probability']:.2%}) "
                f"-> Repair {branch['action']}"
            )

    else:
        print("\nRecommendation: INTERVENE IMMEDIATELY")