"""평가 지표. y는 부도(1)와 정상(0), p는 예측한 부도율."""

import numpy as np
from scipy.stats import rankdata

from . import config as c


def gini(y: np.ndarray, p: np.ndarray) -> float:
    """2 × AUC - 1. 부도나 정상이 하나도 없으면 NaN."""
    bad = int(y.sum())
    good = len(y) - bad
    if bad == 0 or good == 0:
        return float("nan")
    auc = (rankdata(p)[y == 1].sum() - bad * (bad + 1) / 2) / (bad * good)
    return float(2 * auc - 1)


def ks(y: np.ndarray, p: np.ndarray) -> float:
    """점수 순서로 쌓은 부도와 정상 비율의 가장 큰 차이."""
    if y.min() == y.max():
        return float("nan")
    order = np.argsort(p, kind="stable")
    bad = np.cumsum(y[order]) / y.sum()
    good = np.cumsum(1 - y[order]) / (1 - y).sum()
    last_of_tie = np.append(np.diff(p[order]) > 0, True)
    return float(np.abs(bad - good)[last_of_tie].max())


def brier(y: np.ndarray, p: np.ndarray) -> float:
    """예측 부도율과 실제 결과의 차이를 제곱해 평균 낸 값. 순위와 부도율 수준을 함께 본다."""
    return float(np.mean((p - y) ** 2))


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """예측 부도율 순서로 건수가 같은 구간을 만들고, 구간마다 예측과 실제의 차이를 재서 평균 낸다."""
    groups = np.array_split(np.argsort(p, kind="stable"), bins)
    return float(sum(len(rows) * abs(p[rows].mean() - y[rows].mean()) for rows in groups) / len(y))


def keep_safest(p: np.ndarray, reject: float = c.REJECT_SHARE) -> np.ndarray:
    """가장 위험해 보이는 reject만큼을 거절하고 남은 대출의 위치."""
    return np.argsort(p, kind="stable")[: round(len(p) * (1 - reject))]


def decile_edges(p: np.ndarray) -> list[float]:
    return np.quantile(p, np.arange(1, 10) / 10).tolist()


def psi(edges: list[float], p: np.ndarray) -> float:
    """기준 기간의 십분위 경계(edges)로 나눴을 때 분포가 달라진 정도. 0이면 그대로다."""
    share = np.bincount(np.searchsorted(edges, p), minlength=10) / len(p)
    share = np.maximum(share, 1e-6)
    return float(np.sum((share - 0.1) * np.log(share / 0.1)))


def resample_quarters(n: int, block: int = c.BOOTSTRAP_BLOCK, draws: int = c.BOOTSTRAP_DRAWS) -> np.ndarray:
    """이어진 분기를 한 묶음으로 뽑아 n개씩 채운 분기 번호. 크기는 (draws, n)이다."""
    starts = np.random.default_rng(c.SEED).integers(0, n - block + 1, size=(draws, -(-n // block)))
    return (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n]


def interval(values: np.ndarray) -> list[float]:
    """다시 뽑아 계산한 값들의 95% 구간."""
    return np.quantile(values, [0.025, 0.975]).tolist()
