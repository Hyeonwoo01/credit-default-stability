"""prepare, validate, final 순서로 실행한다."""

import argparse
import csv
import json
import platform
from importlib.metadata import version
from pathlib import Path

import polars as pl

from . import backtest, evaluate, prepare
from . import config as c

DATA = Path("data/loans.parquet")
RESULTS = Path("results")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m credit_stability", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("prepare", help="원본 zip을 대출별 한 줄로 합치기")
    command.add_argument("--raw", type=Path, default=Path("data/raw"), help="sample_연도.zip이 있는 폴더")
    commands.add_parser("validate", help="검증 기간에서 설정값을 고르고 다섯 가지 방식을 확인하기")
    command = commands.add_parser("final", help="마지막 기간 평가 (한 번만)")
    command.add_argument("--open", action="store_true", help="마지막 기간을 여는 데 동의")
    args = parser.parse_args(argv)
    if args.command == "prepare":
        run_prepare(args.raw)
    elif args.command == "validate":
        run_validate()
    else:
        run_final(args.open)


def run_prepare(raw_dir: Path) -> None:
    loans = prepare.build(raw_dir)
    DATA.parent.mkdir(parents=True, exist_ok=True)
    loans.write_parquet(DATA)
    RESULTS.mkdir(exist_ok=True)
    prepare.summary(loans).write_csv(RESULTS / "data_summary.csv")
    print(f"대출 {loans.height:,}건을 {DATA}에 저장했습니다.")


def run_validate() -> None:
    if (RESULTS / "final.json").exists():
        raise SystemExit("마지막 기간을 이미 열어서 설정값을 다시 고를 수 없습니다.")
    loans = backtest.Loans(pl.read_parquet(DATA))
    trials = []
    for params in c.GRID:
        forecast = backtest.run(loans, *c.VALIDATION, params, methods=("pooled",), log=lambda _: None)
        summary = _score(forecast, evaluate.decile_edges(forecast))[1]
        trials.append(params | {"gini_mean": summary["pooled"]["gini_mean"]})
        print(
            f"잎 {params['num_leaves']}개, 나무 {params['num_trees']}개: 분기별 Gini 평균 {trials[-1]['gini_mean']:.4f}"
        )
    best = max(trials, key=lambda trial: trial["gini_mean"])
    params = {name: best[name] for name in ("num_leaves", "num_trees")}
    forecast = backtest.run(loans, *c.VALIDATION, params)
    edges = evaluate.decile_edges(forecast)
    rows, summary = _score(forecast, edges)
    _save("validation", forecast, rows, {"params": params, "trials": trials, "summary": summary, "decile_edges": edges})


def run_final(opened: bool) -> None:
    done, chosen = RESULTS / "final.json", RESULTS / "validation.json"
    if done.exists():
        raise SystemExit(f"마지막 기간은 이미 열었습니다. 결과는 {done}에 있습니다.")
    if not chosen.exists():
        raise SystemExit("먼저 validate를 실행해 설정값을 고르세요.")
    if not opened:
        raise SystemExit("마지막 기간은 한 번만 엽니다. 준비가 끝났으면 --open을 붙여 다시 실행하세요.")
    validation = json.loads(chosen.read_text(encoding="utf-8"))
    forecast = backtest.run(backtest.Loans(pl.read_parquet(DATA)), *c.FINAL, validation["params"])
    rows, summary = _score(forecast, validation["decile_edges"])
    decision = evaluate.decide(forecast, rows, summary)
    _save("final", forecast, rows, {"params": validation["params"], "summary": summary, "decision": decision})
    print(f"채택: {c.METHODS[decision['adopted']]}")


def _score(forecast: backtest.Forecast, edges: dict[str, list[float]]) -> tuple[list[dict], dict[str, dict]]:
    rows = evaluate.by_quarter(forecast, edges)
    return rows, evaluate.summarize(forecast, rows, edges)


def _save(name: str, forecast: backtest.Forecast, rows: list[dict], report: dict) -> None:
    """집계한 결과만 저장한다. 대출별 예측은 이용 조건 때문에 남기지 않는다."""
    RESULTS.mkdir(exist_ok=True)
    _write_csv(RESULTS / f"{name}_by_quarter.csv", rows)
    _write_csv(RESULTS / f"{name}_weights.csv", forecast.weights)
    _write_csv(RESULTS / f"{name}_scorecard.csv", forecast.points)
    report["versions"] = {"python": platform.python_version()} | {
        package: version(package) for package in ("lightgbm", "numpy", "polars", "scikit-learn", "scipy")
    }
    (RESULTS / f"{name}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for method, values in report["summary"].items():
        gini, kept, ece = values["gini_mean"], values["kept_default_rate"], values["ece"]
        print(f"{c.METHODS[method]}: Gini {gini:.4f}, 20% 거절 뒤 부도율 {kept:.3%}, ECE {ece:.5f}")
    print(f"결과를 {RESULTS} 폴더에 저장했습니다.")


def _write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fields)
        writer.writeheader()
        writer.writerows(
            {key: round(value, 6) if isinstance(value, float) else value for key, value in row.items()} for row in rows
        )


if __name__ == "__main__":
    main()
