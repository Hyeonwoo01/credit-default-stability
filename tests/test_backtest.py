import json

import numpy as np
import polars as pl
import pytest

from credit_stability import __main__ as cli
from credit_stability import backtest
from credit_stability import config as c

SMALL = {"num_leaves": 7, "num_trees": 20}
PARAMS = {model: SMALL for model in c.TUNED}


def quiet(_message) -> None:
    pass


@pytest.mark.parametrize("now", [c.quarter(2016, 1), c.quarter(2022, 3)])
def test_outcomes_not_yet_known_cannot_change_a_forecast(table, now):
    """그때 알 수 없던 부도와 조기 연체를 모두 뒤집어도 예측이 그대로여야 한다."""

    def flip(name: str, lag: int) -> pl.Expr:
        return pl.when(pl.col("quarter") > now - lag).then(1 - pl.col(name)).otherwise(pl.col(name)).alias(name)

    changed = table.with_columns(flip("default", c.DEFAULT_LAG), flip("early", c.EARLY_LAG))
    before = backtest.run(backtest.Loans(table), now, now, PARAMS, log=quiet)
    after = backtest.run(backtest.Loans(changed), now, now, PARAMS, log=quiet)
    assert (before.default != after.default).all()
    assert before.weights == after.weights
    for method in c.METHODS:
        np.testing.assert_array_equal(before.p[method], after.p[method])


def test_known_outcomes_do_change_a_forecast(table):
    """위 시험이 아무 결과도 쓰지 않아서 통과한 것이 아닌지 본다."""
    now = c.quarter(2016, 1)
    changed = table.with_columns(
        pl.when(pl.col("quarter") == now - c.DEFAULT_LAG)
        .then(1 - pl.col("default"))
        .otherwise(pl.col("default"))
        .alias("default")
    )
    before = backtest.run(backtest.Loans(table), now, now, PARAMS, log=quiet)
    after = backtest.run(backtest.Loans(changed), now, now, PARAMS, log=quiet)
    assert all((before.p[method] != after.p[method]).any() for method in c.METHODS)


def test_old_models_join_when_all_their_outcomes_are_known(table):
    loans, ready = backtest.Loans(table), c.quarter(2013, 4) + c.DEFAULT_LAG
    assert loans.known_block(ready - 1, (2011, 2013)) is None
    assert loans.known_block(ready, (2011, 2013)) is not None


def test_recent_model_learns_from_three_years(table):
    now = c.quarter(2015, 1)
    y = backtest.Loans(table).known_default(now, c.RECENT_QUARTERS)[1]
    assert len(y) == table.filter(pl.col("quarter").is_between(c.quarter(2009, 4), c.quarter(2012, 3))).height


def test_unjudged_loans_are_neither_learned_nor_scored(table):
    now = c.quarter(2016, 1)
    unjudged = pl.int_range(pl.len()) % 3 == 0
    changed = table.with_columns(pl.when(~unjudged).then("default").alias("default"))
    loans = backtest.Loans(changed)
    judged = changed.filter(pl.col("default").is_not_null())
    assert len(loans.known_default(now)[1]) == judged.filter(pl.col("quarter") <= now - c.DEFAULT_LAG).height
    forecast = backtest.run(loans, now, now, PARAMS, methods=("scorecard",), log=quiet)
    assert len(forecast.default) == len(forecast.p["scorecard"]) == judged.filter(pl.col("quarter") == now).height
    assert set(forecast.default) == {0, 1}


def test_random_groups_hold_the_same_loans_as_the_time_blocks(table, monkeypatch):
    now, sizes = c.quarter(2013, 1), []
    fit = backtest.models.Boosting.fit
    monkeypatch.setattr(backtest.models.Boosting, "fit", lambda self, X, y: (sizes.append(len(y)), fit(self, X, y))[1])
    backtest.run(backtest.Loans(table), now, now, PARAMS, methods=("equal", "random"), log=quiet)
    by_time, at_random = sizes[:3], sizes[3:]
    assert len(at_random) == 3 and sum(at_random) == sum(by_time) and max(at_random) - min(at_random) <= 1


def test_commands_run_in_order_and_the_final_period_opens_once(table, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(c, "GRID", (SMALL, SMALL | {"num_trees": 10}))
    cli.DATA.parent.mkdir()
    table.write_parquet(cli.DATA)
    with pytest.raises(SystemExit, match="먼저 validate"):
        cli.main(["final", "--open"])
    cli.main(["validate"])
    with pytest.raises(SystemExit, match="한 번만"):
        cli.main(["final"])
    cli.main(["final", "--open"])
    for again in (["final", "--open"], ["validate"]):
        with pytest.raises(SystemExit, match="이미 열"):
            cli.main(again)

    results = tmp_path / "results"
    report = json.loads((results / "final.json").read_text(encoding="utf-8"))
    assert set(report["summary"]) == set(c.METHODS) and report["decision"]["adopted"] in c.CANDIDATES
    assert set(report["params"]) == set(c.TUNED)
    quarters = c.FINAL[1] - c.FINAL[0] + 1
    assert pl.read_csv(results / "final_by_quarter.csv").height == quarters * len(c.METHODS)
    weights = pl.read_csv(results / "final_weights.csv")
    assert weights.height == quarters and weights.columns[-1] == "2017-2019"
