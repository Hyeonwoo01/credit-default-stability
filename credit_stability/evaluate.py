"""예측을 채점하고, 계획서의 채택 기준에 맞춰 어느 방식을 쓸지 정한다."""

import numpy as np

from . import config as c
from . import metrics as m
from .backtest import Forecast


def decile_edges(forecast: Forecast) -> dict[str, list[float]]:
    """PSI의 기준이 되는 십분위 경계. 검증 기간의 예측으로 만들어 둔다."""
    return {method: m.decile_edges(p) for method, p in forecast.p.items()}


def by_quarter(forecast: Forecast, edges: dict[str, list[float]]) -> list[dict]:
    """분기와 방식마다 한 줄씩 채점한 표."""
    rows = []
    for here in forecast.split():
        y = forecast.default[here]
        for method, predicted in forecast.p.items():
            p = predicted[here]
            kept = m.keep_safest(p)
            rows.append(
                {
                    "quarter": c.quarter_name(int(forecast.quarter[here.start])),
                    "method": method,
                    "loans": len(y),
                    "defaults": int(y.sum()),
                    "predicted_rate": float(p.mean()),
                    "gini": m.gini(y, p),
                    "ks": m.ks(y, p),
                    "psi": m.psi(edges[method], p),
                    "kept_loans": len(kept),
                    "kept_defaults": int(y[kept].sum()),
                }
            )
    return rows


def summarize(forecast: Forecast, rows: list[dict], edges: dict[str, list[float]]) -> dict[str, dict]:
    summary = {}
    for method, p in forecast.p.items():
        gini = _column(rows, method, "gini")
        known = ~np.isnan(gini)
        summary[method] = {
            "gini_mean": float(gini[known].mean()),
            "gini_change_per_year": float(np.polyfit(np.flatnonzero(known), gini[known], 1)[0] * 4),
            "ks_mean": float(np.nanmean(_column(rows, method, "ks"))),
            "kept_default_rate": float(
                _column(rows, method, "kept_defaults").sum() / _column(rows, method, "kept_loans").sum()
            ),
            "ece": m.ece(forecast.default, p),
            "brier": m.brier(forecast.default, p),
            "psi": m.psi(edges[method], p),
            "predicted_rate": float(p.mean()),
            "actual_rate": float(forecast.default.mean()),
        }
    return summary


def compare(forecast: Forecast, rows: list[dict], summary: dict[str, dict], simple: str, challenger: str) -> dict:
    """challenger가 simple을 세 가지 기준에서 모두 넘는지 본다."""
    gini = _column(rows, challenger, "gini") - _column(rows, simple, "gini")
    draws = m.resample_quarters(len(gini))
    gini_ci = m.interval(np.nanmean(gini[draws], axis=1))
    ece_ci = m.interval(_resampled_ece(forecast, challenger, draws) - _resampled_ece(forecast, simple, draws))
    better, worse = summary[challenger], summary[simple]
    checks = {
        "gini": gini_ci[0] > 0,
        "kept_default_rate": better["kept_default_rate"] < worse["kept_default_rate"],
        "ece": better["ece"] <= worse["ece"],
    }
    return {
        "simple": simple,
        "challenger": challenger,
        "gini_difference": float(np.nanmean(gini)),
        "gini_ci95": gini_ci,
        "kept_default_rate_difference": better["kept_default_rate"] - worse["kept_default_rate"],
        "ece_difference": better["ece"] - worse["ece"],
        "ece_ci95": ece_ci,
        "checks": checks,
        "passed": all(checks.values()),
    }


def decide(forecast: Forecast, rows: list[dict], summary: dict[str, dict]) -> dict:
    """단순한 쪽부터 비교한다. 시점별 모델은 그때까지 채택된 모델도 넘어야 한다."""
    first = compare(forecast, rows, summary, "scorecard", "pooled")
    adopted = "pooled" if first["passed"] else "scorecard"
    rivals = [
        compare(forecast, rows, summary, rival, "weighted") for rival in dict.fromkeys(("pooled", "recent", adopted))
    ]
    if all(rival["passed"] for rival in rivals):
        adopted = "weighted"
    # 채택과 관계없이, 비중을 조절한 효과만 따로 본다
    effect = compare(forecast, rows, summary, "equal", "weighted")
    return {"adopted": adopted, "comparisons": [first, *rivals], "weighting_effect": effect}


def _column(rows: list[dict], method: str, name: str) -> np.ndarray:
    return np.array([row[name] for row in rows if row["method"] == method], dtype=float)


def _resampled_ece(forecast: Forecast, method: str, draws: np.ndarray, bins: int = 10) -> np.ndarray:
    """분기를 다시 뽑을 때마다 ECE를 구한다. 구간은 전체 기간에서 나눈 것을 그대로 쓴다."""
    p, slices = forecast.p[method], forecast.split()
    number = np.empty(len(p), dtype=int)
    number[np.argsort(p, kind="stable")] = np.arange(len(p)) * bins // len(p)
    gap = np.array([np.bincount(number[here], p[here] - forecast.default[here], bins) for here in slices])
    loans = np.array([here.stop - here.start for here in slices])
    return np.abs(gap[draws].sum(axis=1)).sum(axis=1) / loans[draws].sum(axis=1)
