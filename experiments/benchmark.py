import random
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from src.simulator import GRAPH, EDGE_PROB
from src.inference import (
    reachable,
    build_distributions,
    infer_states,
    rank_roots
)
from src.intervention import (
    SYSTEMS,
    HORIZON,
    BUDGET,
    state_loss,
    rank_interventions
)
from src.information import (
    TEST_COST,
    TEST_TIME,
    rank_investigations
)


TRIALS = 1000

# Edge scale, missing rate, sensitivity,
# false-positive rate, diagnostic accuracy

SCENARIOS = {
    "matched": (1.0, 0.15, 0.85, 0.05, 0.95),
    "noisy_monitoring": (1.0, 0.35, 0.65, 0.15, 0.95),
    "propagation_shift": (0.70, 0.15, 0.85, 0.05, 0.95),
    "diagnostic_shift": (1.0, 0.15, 0.85, 0.05, 0.75),
    "combined_shift": (0.70, 0.35, 0.65, 0.15, 0.75)
}

DISTRIBUTIONS = build_distributions()


def generate_incident(rng, scenario):
    scale, missing, sensitivity, fpr, accuracy = scenario

    root = rng.choice(list(GRAPH))
    active = {node: [] for node in GRAPH}

    for (source, target), probability in EDGE_PROB.items():
        if rng.random() < min(1.0, probability * scale):
            active[source].append(target)

    failed = reachable(root, active)
    observations = {}

    for node in GRAPH:
        if rng.random() < missing:
            observations[node] = None
        else:
            p = sensitivity if node in failed else fpr
            observations[node] = rng.random() < p

    return root, failed, observations, accuracy


@lru_cache(maxsize=None)
def choose_policy(observation_key):
    observations = dict(zip(GRAPH, observation_key))

    posterior = infer_states(
        observations, DISTRIBUTIONS
    )

    predicted_root = rank_roots(posterior)[0][0]

    immediate_action, immediate_loss = (
        rank_interventions(posterior)[0]
    )

    test_node, test_loss, branches = (
        rank_investigations(posterior)[0]
    )

    if test_loss < immediate_loss:
        investigation = (test_node, branches)
    else:
        investigation = None

    return predicted_root, immediate_action, investigation


def evaluate_incident(rng, scenario):
    root, failed, observations, accuracy = (
        generate_incident(rng, scenario)
    )

    key = tuple(observations[node] for node in GRAPH)

    predicted, immediate, investigation = (
        choose_policy(key)
    )

    immediate_loss = state_loss(
        root, failed, immediate
    )

    adaptive_loss = immediate_loss

    if investigation is not None:
        test_node, branches = investigation

        p_positive = (
            accuracy if test_node in failed
            else 1 - accuracy
        )

        positive = rng.random() < p_positive
        action = branches[positive]["action"]

        delay_loss = TEST_TIME * sum(
            SYSTEMS[node][0] for node in failed
        )

        adaptive_loss = (
            TEST_COST
            + delay_loss
            + state_loss(
                root,
                failed,
                action,
                horizon=HORIZON - TEST_TIME
            )
        )

    feasible = [None] + [
        node for node, (_, time, cost) in SYSTEMS.items()
        if time <= HORIZON and cost <= BUDGET
    ]

    oracle_loss = min(
        state_loss(root, failed, action)
        for action in feasible
    )

    return {
        "true_root": root,
        "predicted_root": predicted,
        "root_correct": predicted == root,
        "investigated": investigation is not None,
        "no_action_loss": state_loss(root, failed, None),
        "root_only_loss": state_loss(root, failed, predicted),
        "immediate_loss": immediate_loss,
        "adaptive_loss": adaptive_loss,
        "oracle_loss": oracle_loss
    }


def main():
    records = []

    for index, (name, scenario) in enumerate(
        SCENARIOS.items()
    ):
        print(f"Running {name}...")

        rng = random.Random(2027 + index)

        for _ in range(TRIALS):
            row = evaluate_incident(rng, scenario)
            row["scenario"] = name
            records.append(row)

    df = pd.DataFrame(records)

    policies = [
        "no_action_loss",
        "root_only_loss",
        "immediate_loss",
        "adaptive_loss",
        "oracle_loss"
    ]

    summary = []

    for scenario, group in df.groupby(
        "scenario", sort=False
    ):
        print(f"\n--- {scenario} ---")

        print(
            f"Root accuracy: "
            f"{group['root_correct'].mean():.2%}"
        )

        print(
            f"Investigation rate: "
            f"{group['investigated'].mean():.2%}"
        )

        for policy in policies:
            losses = group[policy].to_numpy()

            savings = (
                group["immediate_loss"].to_numpy()
                - losses
            )

            mean_saving = np.mean(savings)

            margin = (
                1.96 * np.std(savings, ddof=1)
                / np.sqrt(len(savings))
            )

            summary.append({
                "scenario": scenario,
                "policy": policy,
                "mean_loss": np.mean(losses),
                "p95_loss": np.percentile(losses, 95),
                "saving_vs_immediate": mean_saving,
                "ci_low": mean_saving - margin,
                "ci_high": mean_saving + margin,
                "root_accuracy": group["root_correct"].mean(),
                "investigation_rate": group["investigated"].mean()
            })

            print(
                f"{policy:20s}: "
                f"mean={np.mean(losses):.2f}  "
                f"P95={np.percentile(losses, 95):.2f}"
            )

        improvement = 100 * (
            1 - group["adaptive_loss"].mean()
            / group["immediate_loss"].mean()
        )

        print(f"Adaptive improvement: {improvement:.2f}%")

    Path("results").mkdir(exist_ok=True)

    df.to_csv("results/benchmark.csv", index=False)

    pd.DataFrame(summary).to_csv(
        "results/benchmark_summary.csv",
        index=False
    )

    print("\nBenchmark results saved.")


if __name__ == "__main__":
    main()