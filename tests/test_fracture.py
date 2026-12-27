import pytest

from src.simulator import GRAPH, propagate_failure
from src.inference import (
    build_distributions,
    infer_states,
    rank_roots
)
from src.intervention import (
    state_loss,
    rank_interventions
)
from src.information import (
    update_after_test,
    rank_investigations
)


@pytest.fixture(scope="module")
def distributions():
    return build_distributions()


@pytest.fixture(scope="module")
def posterior(distributions):
    observations = {
        "order_intake": False,
        "reference_data": None,
        "risk_checks": True,
        "trade_capture": True,
        "confirmation": None,
        "reconciliation": True,
        "settlement": True
    }

    return infer_states(observations, distributions)


def test_deterministic_propagation():
    affected = propagate_failure("reference_data")

    assert "order_intake" not in affected
    assert affected["settlement"] == 3


def test_distribution_normalization(distributions):
    for states in distributions.values():
        assert sum(states.values()) == pytest.approx(1.0)


def test_trade_capture_probability(distributions):
    probability = sum(
        p for failed, p in
        distributions["reference_data"].items()
        if "trade_capture" in failed
    )

    assert probability == pytest.approx(0.824)


def test_posterior_normalization(posterior):
    assert sum(posterior.values()) == pytest.approx(1.0)


def test_missing_observations(distributions):
    observations = {node: None for node in GRAPH}

    posterior = infer_states(observations, distributions)

    for _, probability in rank_roots(posterior):
        assert probability == pytest.approx(1 / len(GRAPH))


def test_state_loss():
    failed = {"risk_checks", "trade_capture"}

    assert state_loss(
        "risk_checks", failed, None
    ) == pytest.approx(2240)

    assert state_loss(
        "risk_checks", failed, "risk_checks"
    ) == pytest.approx(520)

    assert state_loss(
        "risk_checks", failed, "trade_capture"
    ) == pytest.approx(1490)


def test_budget_constraint(posterior):
    actions = rank_interventions(posterior, budget=0)

    assert len(actions) == 1
    assert actions[0][0] is None

    assert rank_investigations(
        posterior, budget=0
    ) == []


def test_diagnostic_update(posterior):
    p_positive, positive = update_after_test(
        posterior, "reference_data", True
    )

    p_negative, negative = update_after_test(
        posterior, "reference_data", False
    )

    assert p_positive + p_negative == pytest.approx(1.0)
    assert sum(positive.values()) == pytest.approx(1.0)
    assert sum(negative.values()) == pytest.approx(1.0)

    for state, probability in posterior.items():
        reconstructed = (
            p_positive * positive[state]
            + p_negative * negative[state]
        )

        assert reconstructed == pytest.approx(probability)


def test_optimal_decision(posterior):
    assert rank_roots(posterior)[0][0] == "reference_data"

    action, loss = rank_interventions(posterior)[0]

    assert action == "risk_checks"
    assert loss == pytest.approx(3053.02, abs=0.01)


def test_value_of_information(posterior):
    _, immediate_loss = rank_interventions(posterior)[0]

    node, loss, branches = rank_investigations(posterior)[0]

    assert node == "reference_data"
    assert loss < immediate_loss

    assert immediate_loss - loss == pytest.approx(
        553.23, abs=0.01
    )

    assert branches[True]["action"] == "reference_data"
    assert branches[False]["action"] == "risk_checks"