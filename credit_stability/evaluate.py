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


def compare(rows: list[dict], summary: dict[str, dict], simple: str, challenger: str) -> dict:
    """challenger가 simple을 세 가지 기준에서 모두 넘는지 본다."""
    gini = _column(rows, challenger, "gini") - _column(rows, simple, "gini")
    interval = m.interval(np.nanmean(gini[m.resample_quarters(len(gini))], axis=1))
    change = {name: summary[challenger][name] - summary[simple][name] for name in ("kept_default_rate", "brier")}
    checks = {
        "gini": interval[0] > 0,
        "kept_default_rate": change["kept_default_rate"] < 0,
        "brier": change["brier"] <= 0,
    }
    return {
        "simple": simple,
        "challenger": challenger,
        "gini_difference": float(np.nanmean(gini)),
        "gini_ci95": interval,
        "kept_default_rate_difference": change["kept_default_rate"],
        "brier_difference": change["brier"],
        "checks": checks,
        "passed": all(checks.values()),
    }


def decide(rows: list[dict], summary: dict[str, dict]) -> dict:
    """단순한 후보부터 차례로 본다. 복잡한 후보는 그보다 단순한 후보를 모두 넘어야 하고,
    시점별 LightGBM은 최근 LightGBM도 넘어야 한다.
    """
    candidates = tuple(c.CANDIDATES)
    adopted, comparisons = candidates[0], []
    for i, challenger in enumerate(candidates[1:], start=1):
        rivals = candidates[:i] if challenger == "pooled" else (*candidates[:i], "recent")
        results = [compare(rows, summary, rival, challenger) for rival in rivals]
        if all(result["passed"] for result in results):
            adopted = challenger
        comparisons += results
    # 채택과 관계없이, 여러 모델을 평균 낸 효과를 빼고 시기별로 나눈 효과만 따로 본다
    return {"adopted": adopted, "comparisons": comparisons, "split_effect": compare(rows, summary, "random", "equal")}


def _column(rows: list[dict], method: str, name: str) -> np.ndarray:
    return np.array([row[name] for row in rows if row["method"] == method], dtype=float)
