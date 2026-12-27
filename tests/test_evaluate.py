import numpy as np
import pytest
from scipy.special import expit

from credit_stability import config as c
from credit_stability import evaluate
from credit_stability import metrics as m
from credit_stability.backtest import Forecast


def forecast(**models: tuple[float, float]) -> Forecast:
    """모델마다 (잡음, 부도율 수준의 오차)를 정해 만든 예측. 잡음이 작을수록 순위를 잘 맞힌다."""
    rng = np.random.default_rng(0)
    quarter = np.repeat(np.arange(c.FINAL[0], c.FINAL[1] + 1), 2000)
    risk = rng.normal(-3, 1.2, len(quarter))
    default = (rng.random(len(quarter)) < expit(risk)).astype(np.int8)
    p = {name: expit(risk + rng.normal(0, noise, len(risk)) + level) for name, (noise, level) in models.items()}
    return Forecast(quarter, default, p, [], [])


def decide(result: Forecast) -> dict:
    edges = evaluate.decile_edges(result)
    rows = evaluate.by_quarter(result, edges)
    return evaluate.decide(result, rows, evaluate.summarize(result, rows, edges))


@pytest.mark.parametrize(
    "models, adopted",
    [
        # 시점별 모델이 모두를 넘는 경우
        ({"scorecard": (1.2, 0), "pooled": (0.8, 0), "recent": (0.9, 0), "weighted": (0.2, 0)}, "weighted"),
        # 누적보다는 낫지만 최근 모델을 넘지 못한 경우
        ({"scorecard": (1.2, 0), "pooled": (0.8, 0), "recent": (0.2, 0), "weighted": (0.5, 0)}, "pooled"),
        # 순위는 더 낫지만 부도율 오차가 커진 경우
        ({"scorecard": (0.8, 0), "pooled": (0.4, 1), "recent": (0.4, 1), "weighted": (0.1, 1)}, "scorecard"),
    ],
)
def test_complex_model_is_adopted_only_when_it_passes_every_check(models, adopted):
    assert decide(forecast(**models, equal=models["weighted"]))["adopted"] == adopted


def test_identical_models_do_not_pass():
    result = forecast(scorecard=(0.5, 0), pooled=(0.5, 0), recent=(0.5, 0), weighted=(0.5, 0), equal=(0.5, 0))
    result.p["pooled"] = result.p["scorecard"]
    first = decide(result)["comparisons"][0]
    assert first["gini_difference"] == 0 and first["ece_ci95"] == [0, 0] and not first["passed"]


def test_resampled_ece_matches_the_plain_one_without_resampling():
    result = forecast(pooled=(0.5, 0.3))
    every_quarter_once = np.arange(len(result.split()))[None, :]
    assert evaluate._resampled_ece(result, "pooled", every_quarter_once)[0] == pytest.approx(
        m.ece(result.default, result.p["pooled"])
    )


def test_quarter_table_counts_every_loan_once():
    result = forecast(pooled=(0.5, 0))
    rows = evaluate.by_quarter(result, evaluate.decile_edges(result))
    assert [row["quarter"] for row in rows] == [c.quarter_name(q) for q in range(c.FINAL[0], c.FINAL[1] + 1)]
    assert (
        sum(row["loans"] for row in rows) == len(result.default)
        and sum(row["defaults"] for row in rows) == result.default.sum()
    )
