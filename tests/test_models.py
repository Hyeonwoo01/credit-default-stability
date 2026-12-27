import numpy as np
import pytest
from scipy.special import expit

from credit_stability import config as c
from credit_stability import models


@pytest.fixture(scope="module")
def loans(table):
    return table.select(c.FEATURES).to_numpy().astype(np.float32), table["default"].to_numpy()


def test_scorecard_gives_more_points_to_higher_credit_scores(loans):
    card = models.Scorecard().fit(*loans)
    points = [row["points"] for row in card.points() if row["variable"] == "fico" and row["bin"] != "missing"]
    assert len(points) == 10 and points == sorted(points)


def test_points_add_up_to_the_score_of_a_loan(loans):
    X = loans[0][:200]
    card = models.Scorecard().fit(*loans)
    table = {(row["variable"], row["bin"]): row["points"] for row in card.points()}
    total = np.zeros(len(X))
    for variable in card.variables:
        numbers = models._bin_numbers(X[:, c.FEATURES.index(variable.name)], variable.edges, len(variable.labels))
        total += [table[variable.name, variable.labels[number]] for number in numbers]
    expected = 600 + 20 / np.log(2) * (-card.raw(X) - np.log(50))
    assert total == pytest.approx(expected, abs=0.05 * len(card.variables) + 0.01)


def test_scorecard_drops_weak_variables_and_reversed_coefficients(loans):
    card = models.Scorecard().fit(*loans)
    names = {variable.name for variable in card.variables}
    assert "fico" in names and "upb_ratio" not in names
    assert (card.coefficients <= 0).all()


def test_both_models_never_lower_the_risk_when_credit_score_falls(loans):
    X = np.repeat(loans[0][1:2], 50, axis=0)
    X[:, c.FEATURES.index("fico")] = np.linspace(820, 600, 50)
    for model in (models.Scorecard(), models.Boosting({"num_leaves": 15, "num_trees": 50})):
        assert (np.diff(model.fit(*loans).raw(X)) >= -1e-9).all()


def test_level_shift_matches_the_actual_rate_and_keeps_the_order():
    raw = np.random.default_rng(0).normal(-3, 1, 10_000)
    y = (np.arange(10_000) % 50 == 0).astype(np.int8)
    p = expit(raw + models.level_shift(raw, y))
    assert p.mean() == pytest.approx(0.02)
    assert (np.argsort(p) == np.argsort(raw)).all()


def test_weight_goes_to_the_model_that_explains_early_delinquency():
    rng = np.random.default_rng(0)
    useful, useless = rng.normal(0, 1, (2, 20_000))
    early = (rng.random(20_000) < expit(-3 + useful)).astype(np.int8)
    weights = models.mixing_weights(np.column_stack([useful, useless]), early)
    assert weights[0] > 0.95 and weights[1] >= 0 and weights.sum() == pytest.approx(1)


def test_weights_are_equal_when_no_model_helps():
    rng = np.random.default_rng(0)
    signal = rng.normal(0, 1, 20_000)
    early = (rng.random(20_000) < expit(-3 - signal)).astype(np.int8)  # 두 모델 모두 위험을 거꾸로 봄
    assert models.mixing_weights(np.column_stack([signal, 2 * signal]), early).tolist() == [0.5, 0.5]
