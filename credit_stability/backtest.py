"""분기마다 그때 알 수 있던 결과만 써서 새 대출의 부도율을 예측한다."""

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.special import expit

from . import config as c
from . import models

UNKNOWN = -1  # 유예나 재난 때문에 정상인지 부도인지 판정하지 않은 대출


class Loans:
    """대출 자료. 부도와 조기 연체는 그 분기에 알 수 있던 것만, 판정한 대출만 꺼내 준다."""

    def __init__(self, table: pl.DataFrame):
        table = table.sort("quarter", maintain_order=True)
        self.quarter = table["quarter"].to_numpy()
        self.X = table.select(c.FEATURES).to_numpy().astype(np.float32)
        self._default = table["default"].fill_null(UNKNOWN).to_numpy()
        self._early = table["early"].fill_null(UNKNOWN).to_numpy()

    def known_default(self, now: int, quarters: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """부도 여부를 알 수 있던 대출. quarters를 주면 그중 가장 최근 것만 꺼낸다."""
        last = now - c.DEFAULT_LAG
        return self._between(self._default, last - quarters + 1 if quarters else 0, last)

    def known_early(self, now: int, quarters: int) -> tuple[np.ndarray, np.ndarray]:
        last = now - c.EARLY_LAG
        return self._between(self._early, last - quarters + 1, last)

    def known_block(self, now: int, block: tuple[int, int]) -> tuple[np.ndarray, np.ndarray] | None:
        """block 기간에 나간 대출. 결과가 다 나오지 않았으면 None."""
        first, last = c.quarter(block[0], 1), c.quarter(block[1], 4)
        return self._between(self._default, first, last) if last <= now - c.DEFAULT_LAG else None

    def applicants(self, now: int) -> np.ndarray:
        """now 분기에 나간 대출. 판정하지 않은 대출은 채점할 수 없으니 예측도 하지 않는다."""
        return self.X[self._judged(self._default, now, now)]

    def answers(self, first: int, last: int) -> tuple[np.ndarray, np.ndarray]:
        """분기와 실제 부도. 예측이 모두 끝난 뒤 채점할 때만 쓴다."""
        rows = self._judged(self._default, first, last)
        return self.quarter[rows], self._default[rows]

    def _between(self, labels: np.ndarray, first: int, last: int) -> tuple[np.ndarray, np.ndarray]:
        rows = self._judged(labels, first, last)
        return self.X[rows], labels[rows]

    def _judged(self, labels: np.ndarray, first: int, last: int) -> np.ndarray:
        return (self.quarter >= first) & (self.quarter <= last) & (labels != UNKNOWN)


@dataclass
class Forecast:
    quarter: np.ndarray
    default: np.ndarray
    p: dict[str, np.ndarray]  # 방식마다 예측한 부도율
    weights: list[dict]  # 분기마다 시점별 모델에 준 비중
    points: list[dict]  # 마지막으로 만든 점수표

    def split(self) -> list[slice]:
        """분기마다 대출이 놓인 자리. 대출은 분기 순서로 놓여 있다."""
        starts = np.flatnonzero(np.diff(self.quarter, prepend=-1)).tolist()
        return [slice(start, end) for start, end in zip(starts, [*starts[1:], len(self.quarter)])]


@dataclass
class Mixture:
    """여러 모델의 로그 오즈를 정해진 비중으로 섞은 모델."""

    parts: list[models.Boosting]
    weights: np.ndarray

    def raw(self, X: np.ndarray) -> np.ndarray:
        return _raws(self.parts, X) @ self.weights


def run(loans: Loans, first: int, last: int, params: dict[str, dict], methods=tuple(c.METHODS), log=print) -> Forecast:
    """first 분기부터 last 분기까지 차례로 예측한다. 시점별이 아닌 모델은 해마다 1분기에 다시 학습한다."""
    single, blocks, shuffled = {}, {}, []
    predictions, weights = {method: [] for method in methods}, []
    for now in range(first, last + 1):
        if now == first or now % 4 == 0:
            single = _train_single(loans, now, params, methods)
            log(f"{c.quarter_name(now)} 다시 학습")
        if "blocks" in params and _add_blocks(loans, now, params["blocks"], blocks, log) and "random" in methods:
            shuffled = _train_shuffled(loans, now, params["blocks"], blocks)

        current = single | _mix(loans, now, list(blocks.values()), shuffled, methods)
        X, (X_level, y_level) = loans.applicants(now), loans.known_default(now, c.LEVEL_QUARTERS)
        for method in methods:
            raw = current[method].raw
            predictions[method].append(expit(raw(X) + models.level_shift(raw(X_level), y_level)))
        if "weighted" in methods:
            row = {f"{a}-{b}": round(float(w), 4) for (a, b), w in zip(blocks, current["weighted"].weights)}
            weights.append({"quarter": c.quarter_name(now)} | row)
    points = single["scorecard"].points() if "scorecard" in single else []
    return Forecast(
        *loans.answers(first, last), {method: np.concatenate(p) for method, p in predictions.items()}, weights, points
    )


def _train_single(loans: Loans, now: int, params: dict[str, dict], methods) -> dict:
    trained = {}
    if "scorecard" in methods:
        trained["scorecard"] = models.Scorecard().fit(*loans.known_default(now))
    if "pooled" in methods:
        trained["pooled"] = models.Boosting(params["pooled"]).fit(*loans.known_default(now))
    if "recent" in methods:
        trained["recent"] = models.Boosting(params["recent"]).fit(*loans.known_default(now, c.RECENT_QUARTERS))
    return trained


def _add_blocks(loans: Loans, now: int, params: dict, blocks: dict, log) -> bool:
    """결과가 모두 나온 3년의 모델을 blocks에 더한다. 더한 것이 있으면 True."""
    before = len(blocks)
    for block in c.BLOCKS:
        if block not in blocks and (data := loans.known_block(now, block)):
            blocks[block] = models.Boosting(params).fit(*data)
            log(f"{c.quarter_name(now)} {block[0]}-{block[1]}년 모델 추가")
    return len(blocks) > before


def _train_shuffled(loans: Loans, now: int, params: dict, blocks: dict) -> list[models.Boosting]:
    """시점별 모델과 같은 대출을 같은 수로, 시기와 관계없이 나눠 학습한다. 평균 낸 효과만 보는 대조군이다."""
    data = [loans.known_block(now, block) for block in blocks]
    X, y = np.concatenate([X for X, _ in data]), np.concatenate([y for _, y in data])
    group = np.random.default_rng(c.SEED).permutation(len(y)) % len(blocks)
    return [models.Boosting(params).fit(X[group == i], y[group == i]) for i in range(len(blocks))]


def _mix(loans: Loans, now: int, parts: list, shuffled: list, methods) -> dict[str, Mixture]:
    mixtures = {}
    if "equal" in methods:
        mixtures["equal"] = Mixture(parts, np.full(len(parts), 1 / len(parts)))
    if "random" in methods:
        mixtures["random"] = Mixture(shuffled, np.full(len(shuffled), 1 / len(shuffled)))
    if "weighted" in methods:
        X, early = loans.known_early(now, c.WEIGHT_QUARTERS)
        mixtures["weighted"] = Mixture(parts, models.mixing_weights(_raws(parts, X), early))
    return mixtures


def _raws(parts: list[models.Boosting], X: np.ndarray) -> np.ndarray:
    return np.column_stack([part.raw(X) for part in parts])
