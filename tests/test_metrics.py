import numpy as np
import pytest
from sklearn.metrics import roc_auc_score, roc_curve

from credit_stability import config as c
from credit_stability import metrics as m


@pytest.fixture
def sample():
    rng = np.random.default_rng(1)
    p = np.round(rng.beta(1, 20, 5000), 3)  # 같은 값이 섞이게 반올림한다
    return (rng.random(5000) < p).astype(np.int8), p


def test_gini_and_ks_match_scikit_learn_with_ties(sample):
    y, p = sample
    false_positive, true_positive, _ = roc_curve(y, p)
    assert m.gini(y, p) == pytest.approx(2 * roc_auc_score(y, p) - 1)
    assert m.ks(y, p) == pytest.approx((true_positive - false_positive).max())


def test_gini_and_ks_are_unknown_without_defaults():
    y, p = np.zeros(5, np.int8), np.arange(5.0)
    assert np.isnan(m.gini(y, p)) and np.isnan(m.ks(y, p))


def test_ece_grows_when_the_level_is_wrong(sample):
    y, p = sample
    assert m.ece(y, p) < 0.01 < m.ece(y, 2 * p)


def test_riskiest_fifth_is_rejected():
    assert sorted(m.keep_safest(np.array([0.3, 0.9, 0.1, 0.4, 0.2]), 0.2)) == [0, 2, 3, 4]


def test_psi_is_zero_until_the_distribution_moves(sample):
    p = sample[1] + np.random.default_rng(2).normal(0, 1e-6, 5000)
    edges = m.decile_edges(p)
    assert m.psi(edges, p) == pytest.approx(0, abs=1e-6)
    assert m.psi(edges, p * 1.5) > 0.05


def test_resampling_keeps_neighbouring_quarters_together():
    draws = m.resample_quarters(29)
    assert draws.shape == (c.BOOTSTRAP_DRAWS, 29) and draws.min() == 0 and draws.max() == 28
    assert (np.diff(draws[:, :4], axis=1) == 1).all()


def test_interval_excludes_zero_only_for_a_clear_difference():
    noise = np.random.default_rng(3).normal(0, 0.01, 29)
    noise -= noise.mean()
    draws = m.resample_quarters(29)
    low, high = m.interval((noise + 0.02)[draws].mean(axis=1))
    assert 0 < low < 0.02 < high
    low, high = m.interval(noise[draws].mean(axis=1))
    assert low < 0 < high
