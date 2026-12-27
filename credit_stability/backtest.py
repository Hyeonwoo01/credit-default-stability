"""분기마다 그때 알 수 있던 결과만 써서 새 대출의 부도율을 예측한다."""

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.special import expit

from . import config as c
from . import models


class Loans:
    """대출 자료. 부도와 조기 연체는 그 분기에 알 수 있던 것만 꺼내 준다."""

    def __init__(self, table: pl.DataFrame):
        table = table.sort("quarter", maintain_order=True)
        self.quarter = table["quarter"].to_numpy()
        self.X = table.select(c.FEATURES).to_numpy().astype(np.float32)
        self._default = table["default"].to_numpy()
        self._early = table["early"].to_numpy()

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
        return self.X[self.quarter == now]

    def answers(self, first: int, last: int) -> tuple[np.ndarray, np.ndarray]:
        """분기와 실제 부도. 예측이 모두 끝난 뒤 채점할 때만 쓴다."""
        rows = (self.quarter >= first) & (self.quarter <= last)
        return self.quarter[rows], self._default[rows]

    def _between(self, labels: np.ndarray, first: int, last: int) -> tuple[np.ndarray, np.ndarray]:
        rows = (self.quarter >= first) & (self.quarter <= last)
        return self.X[rows], labels[rows]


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


def run(loans: Loans, first: int, last: int, params: dict, methods=tuple(c.METHODS), log=print) -> Forecast:
    """first 분기부터 last 분기까지 차례로 예측한다. 시점별이 아닌 모델은 해마다 1분기에 다시 학습한다."""
    single, blocks, weights = {}, {}, []
    predictions = {method: [] for method in methods}
    for now in range(first, last + 1):
        if now == first or now % 4 == 0:
            single = _train_single(loans, now, params, methods)
            log(f"{c.quarter_name(now)} 다시 학습")
        if {"weighted", "equal"} & set(methods):
            _add_blocks(loans, now, params, blocks, log)

        X, (X_level, y_level) = loans.applicants(now), loans.known_default(now, c.LEVEL_QUARTERS)
        for method, model in single.items():
            predictions[method].append(_probability(model.raw(X), model.raw(X_level), y_level))
        if blocks:
            X_early, y_early = loans.known_early(now, c.WEIGHT_QUARTERS)
            mix = {
                "weighted": models.mixing_weights(_raws(blocks, X_early), y_early),
                "equal": np.full(len(blocks), 1 / len(blocks)),
            }
            raws, raws_level = _raws(blocks, X), _raws(blocks, X_level)
            for method in mix.keys() & set(methods):
                predictions[method].append(_probability(raws @ mix[method], raws_level @ mix[method], y_level))
            weights.append(
                {"quarter": c.quarter_name(now)}
                | {f"{a}-{b}": round(float(w), 4) for (a, b), w in zip(blocks, mix["weighted"])}
            )
    points = single["scorecard"].points() if "scorecard" in single else []
    return Forecast(
        *loans.answers(first, last), {method: np.concatenate(p) for method, p in predictions.items()}, weights, points
    )


def _train_single(loans: Loans, now: int, params: dict, methods) -> dict:
    everything, recent = loans.known_default(now), loans.known_default(now, c.RECENT_QUARTERS)
    trained = {}
    if "scorecard" in methods:
        trained["scorecard"] = models.Scorecard().fit(*everything)
    if "pooled" in methods:
        trained["pooled"] = models.Boosting(params).fit(*everything)
    if "recent" in methods:
        trained["recent"] = models.Boosting(params).fit(*recent)
    return trained


def _add_blocks(loans: Loans, now: int, params: dict, blocks: dict, log) -> None:
    for block in c.BLOCKS:
        if block not in blocks and (data := loans.known_block(now, block)):
            blocks[block] = models.Boosting(params).fit(*data)
            log(f"{c.quarter_name(now)} {block[0]}-{block[1]}년 모델 추가")


def _raws(blocks: dict, X: np.ndarray) -> np.ndarray:
    return np.column_stack([model.raw(X) for model in blocks.values()])


def _probability(raw: np.ndarray, raw_level: np.ndarray, y_level: np.ndarray) -> np.ndarray:
    return expit(raw + models.level_shift(raw_level, y_level))
