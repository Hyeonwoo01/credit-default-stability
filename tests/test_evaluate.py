import numpy as np
import pytest
from scipy.special import expit

from credit_stability import config as c
from credit_stability import evaluate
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
    return evaluate.decide(rows, evaluate.summarize(result, rows, edges))


def scenario(scorecard, pooled, recent, equal, weighted) -> Forecast:
    return forecast(scorecard=scorecard, pooled=pooled, recent=recent, equal=equal, weighted=weighted, random=pooled)


@pytest.mark.parametrize(
    "models, adopted",
    [
        # 뒤로 갈수록 나아져서 가장 복잡한 방식까지 채택되는 경우
        (
            {"scorecard": (1.4, 0), "pooled": (1.0, 0), "recent": (1.0, 0), "equal": (0.6, 0), "weighted": (0.2, 0)},
            "weighted",
        ),
        # 비중을 조절해도 나아지지 않아 같은 비중에서 멈추는 경우
        (
            {"scorecard": (1.4, 0), "pooled": (1.0, 0), "recent": (1.0, 0), "equal": (0.2, 0), "weighted": (0.6, 0)},
            "equal",
        ),
        # 시점별 모델이 최근 모델을 넘지 못한 경우
        (
            {"scorecard": (1.4, 0), "pooled": (1.0, 0), "recent": (0.1, 0), "equal": (0.6, 0), "weighted": (0.5, 0)},
            "pooled",
        ),
        # 누적 모델은 점수표만 못하지만 시점별 모델은 둘 다 넘은 경우
        (
            {"scorecard": (0.8, 0), "pooled": (1.2, 0), "recent": (1.2, 0), "equal": (0.2, 0), "weighted": (0.5, 0)},
            "equal",
        ),
        # 순위는 더 낫지만 부도율 수준이 크게 틀린 경우
        (
            {"scorecard": (0.8, 0), "pooled": (0.4, 1), "recent": (0.4, 1), "equal": (0.1, 1), "weighted": (0.1, 1)},
            "scorecard",
        ),
    ],
)
def test_complex_model_is_adopted_only_when_it_beats_every_simpler_one(models, adopted):
    assert decide(scenario(**models))["adopted"] == adopted


def test_only_the_level_check_fails_when_the_ranking_is_better_but_the_level_is_wrong():
    result = scenario(scorecard=(0.8, 0), pooled=(0.4, 1), recent=(0.4, 1), equal=(0.1, 1), weighted=(0.1, 1))
    checks = decide(result)["comparisons"][0]["checks"]
    assert checks == {"gini": True, "kept_default_rate": True, "brier": False}


def test_the_same_model_does_not_pass_against_itself():
    result = scenario(*[(0.5, 0)] * 5)
    result.p["pooled"] = result.p["scorecard"]
    first = decide(result)["comparisons"][0]
    assert first["gini_difference"] == 0 and not first["passed"]


def test_quarter_table_counts_every_loan_once():
    result = forecast(pooled=(0.5, 0))
    rows = evaluate.by_quarter(result, evaluate.decile_edges(result))
    assert [row["quarter"] for row in rows] == [c.quarter_name(q) for q in range(c.FINAL[0], c.FINAL[1] + 1)]
    assert (
        sum(row["loans"] for row in rows) == len(result.default)
        and sum(row["defaults"] for row in rows) == result.default.sum()
    )
