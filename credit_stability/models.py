"""점수표, LightGBM, 부도율 수준 맞추기, 시점별 모델의 비중."""

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit
from sklearn.isotonic import isotonic_regression
from sklearn.linear_model import LogisticRegression

from . import config as c

# 정상 50건에 부도 1건이면 600점, 정상의 비율이 두 배가 될 때마다 20점씩 오른다
BASE_POINTS, BASE_ODDS, DOUBLE_POINTS = 600, 50, 20


@dataclass
class Variable:
    """구간으로 나눈 변수 하나. 마지막 구간은 값이 비어 있는 대출이다."""

    name: str
    edges: np.ndarray | None  # 숫자 변수를 나누는 경계. 글자 변수면 None
    labels: list[str]
    share: np.ndarray
    default_rate: np.ndarray
    woe: np.ndarray  # 클수록 안전한 구간
    iv: float

    def to_woe(self, X: np.ndarray) -> np.ndarray:
        return self.woe[_bin_numbers(X[:, c.FEATURES.index(self.name)], self.edges, len(self.labels))]


def split_variable(name: str, x: np.ndarray, y: np.ndarray, bins: int = 10) -> Variable:
    if name in c.CATEGORICAL:
        edges, labels = None, list(c.CATEGORICAL[name])
    else:
        edges = np.unique(np.nanquantile(x, np.arange(1, bins) / bins))
        bounds = ["-inf", *(f"{edge:g}" for edge in edges), "inf"]
        labels = [f"({low}, {high}]" for low, high in zip(bounds, bounds[1:])]
    labels.append("missing")
    numbers = _bin_numbers(x, edges, len(labels))
    total = np.bincount(numbers, minlength=len(labels)).astype(float)
    bad = np.bincount(numbers, weights=y, minlength=len(labels))
    if name in c.DIRECTION:
        bad[:-1] = _one_direction(bad[:-1], total[:-1], c.DIRECTION[name])
    good = total - bad
    good_share, bad_share = (good + 0.5) / (good.sum() + 0.5), (bad + 0.5) / (bad.sum() + 0.5)
    woe = np.where(total > 0, np.log(good_share / bad_share), 0.0)
    return Variable(
        name,
        edges,
        labels,
        total / total.sum(),
        bad / np.maximum(total, 1),
        woe,
        float(np.sum((good_share - bad_share) * woe)),
    )


def _bin_numbers(x: np.ndarray, edges: np.ndarray | None, count: int) -> np.ndarray:
    numbers = np.nan_to_num(x) if edges is None else np.searchsorted(edges, x)
    return np.where(np.isnan(x), count - 1, numbers).astype(int)


def _one_direction(bad: np.ndarray, total: np.ndarray, direction: int) -> np.ndarray:
    """부도율이 구간 순서대로 한쪽으로만 움직이게 고친다. LightGBM에도 같은 방향을 건다."""
    used = total > 0
    fixed = bad.copy()
    rate = isotonic_regression(bad[used] / total[used], sample_weight=total[used], increasing=direction > 0)
    fixed[used] = rate * total[used]
    return fixed


class Scorecard:
    """변수를 구간으로 나눠 점수로 바꾼 로지스틱 회귀."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Scorecard":
        variables = [split_variable(name, X[:, i], y) for i, name in enumerate(c.FEATURES)]
        self.variables = [variable for variable in variables if variable.iv >= c.MIN_IV]
        if not self.variables:
            raise ValueError(f"IV가 {c.MIN_IV} 이상인 변수가 없습니다")
        while True:
            model = LogisticRegression(max_iter=1000).fit(self._woe(X), y)
            # WOE가 클수록 안전하니 계수는 음수여야 한다. 비슷한 변수끼리 겹쳐 뒤집힌 것은 하나씩 뺀다
            worst = int(model.coef_[0].argmax())
            if model.coef_[0][worst] <= 0:
                break
            self.variables.pop(worst)
        self.coefficients, self.intercept = model.coef_[0], float(model.intercept_[0])
        return self

    def raw(self, X: np.ndarray) -> np.ndarray:
        """부도 쪽 로그 오즈. LightGBM의 raw_score와 같은 단위다."""
        return self.intercept + self._woe(X) @ self.coefficients

    def points(self) -> list[dict]:
        """변수와 구간마다 받는 점수. 모두 더하면 그 대출의 점수가 되고, 높을수록 안전하다."""
        factor = DOUBLE_POINTS / np.log(2)
        base = (BASE_POINTS - factor * (np.log(BASE_ODDS) + self.intercept)) / len(self.variables)
        return [
            {
                "variable": v.name,
                "bin": label,
                "share": round(float(share), 4),
                "default_rate": round(float(rate), 5),
                "points": round(float(base - factor * coefficient * woe), 1),
            }
            for v, coefficient in zip(self.variables, self.coefficients)
            for label, share, rate, woe in zip(v.labels, v.share, v.default_rate, v.woe)
            if share > 0
        ]

    def _woe(self, X: np.ndarray) -> np.ndarray:
        return np.column_stack([variable.to_woe(X) for variable in self.variables])


class Boosting:
    """LightGBM. 신용점수처럼 방향이 분명한 변수는 위험이 커지는 방향을 고정한다."""

    def __init__(self, params: dict):
        self.trees = params["num_trees"]
        self.settings = {
            "objective": "binary",
            "num_leaves": params["num_leaves"],
            "learning_rate": 0.05,
            "min_data_in_leaf": 500,
            "feature_fraction": 0.9,
            "lambda_l2": 10.0,
            "monotone_constraints": [c.DIRECTION.get(name, 0) for name in c.FEATURES],
            "seed": c.SEED,
            "deterministic": True,
            "force_col_wise": True,
            "verbosity": -1,
        }

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Boosting":
        data = lgb.Dataset(X, y, feature_name=list(c.FEATURES), categorical_feature=list(c.CATEGORICAL))
        self.model = lgb.train(self.settings, data, num_boost_round=self.trees)
        return self

    def raw(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X, raw_score=True)


def level_shift(raw: np.ndarray, y: np.ndarray) -> float:
    """평균 예측이 실제 부도율과 같아지게 하는 절편. 대출 사이의 순위는 바뀌지 않는다."""
    actual = y.mean()
    if not 0 < actual < 1:
        return 0.0
    return float(brentq(lambda shift: expit(raw + shift).mean() - actual, -30, 30))


def mixing_weights(raws: np.ndarray, early: np.ndarray) -> np.ndarray:
    """조기 연체를 가장 잘 설명하는 모델 비중. 모두 0 이상이고 합은 1이다.

    raws는 (대출 수, 모델 수) 크기의 로그 오즈다. 조기 연체는 부도보다 잦아서 절편을 따로 맞추고 버린다.
    """
    count = raws.shape[1]

    def loss(theta: np.ndarray) -> tuple[float, np.ndarray]:
        z = theta[0] + raws @ theta[1:]
        error = expit(z) - early
        return float(np.mean(np.logaddexp(0, z) - early * z)), np.append(error.mean(), raws.T @ error / len(z))

    start = np.append(0.0, np.full(count, 1 / count))
    weights = minimize(loss, start, jac=True, method="L-BFGS-B", bounds=[(None, None)] + [(0, None)] * count).x[1:]
    if weights.sum() < 1e-8:
        return np.full(count, 1 / count)
    return weights / weights.sum()
