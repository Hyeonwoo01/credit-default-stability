"""Freddie Mac 표본 zip을 대출별 한 줄로 합치고 부도와 조기 연체를 정한다."""

import zipfile
from pathlib import Path

import polars as pl

from . import config as c

# 2026년 7월(Release 47)부터 쓰는 파일 형식. 열 위치는 0부터 센다
ORIGINATION_WIDTH = 31
ORIGINATION = {
    0: "fico",
    1: "first_payment",
    2: "first_time",
    5: "mi",
    6: "units",
    7: "occupancy",
    8: "cltv",
    9: "dti",
    10: "upb",
    11: "ltv",
    12: "rate",
    13: "channel",
    17: "property_type",
    19: "loan_id",
    20: "purpose",
    21: "term",
    22: "borrowers",
    27: "harp",
}
PERFORMANCE_WIDTH = 35
PERFORMANCE = {0: "loan_id", 1: "period", 3: "status", 8: "zero_balance", 28: "disaster", 29: "assistance"}

MISSING = {"fico": 9999, "mi": 999, "units": 99, "cltv": 999, "dti": 999, "ltv": 999, "borrowers": 99}
LOSS_CODES = (2, 3, 9)  # 제3자 매각, 단기 매각이나 상각, 압류한 집 처분


def build(raw_dir: Path, first_year: int = c.FIRST_YEAR, last_year: int = c.LAST_YEAR, log=print) -> pl.DataFrame:
    paths = {year: raw_dir / f"sample_{year}.zip" for year in range(first_year, last_year + 1)}
    absent = [path.name for path in paths.values() if not path.exists()]
    if absent:
        raise FileNotFoundError(f"{raw_dir} 폴더에 없는 파일: {', '.join(absent)}")
    years = []
    for year, path in paths.items():
        years.append(read_year(path))
        log(f"{year}: 대출 {years[-1].height:,}건, 부도 {years[-1]['default'].mean():.2%}")
    return relative_to_previous_quarter(pl.concat(years)).filter(pl.col("quarter") <= c.FINAL[1])


def read_year(path: Path) -> pl.DataFrame:
    with zipfile.ZipFile(path) as archive:
        loans = _read(archive, ("sample_orig",), ORIGINATION, ORIGINATION_WIDTH)
        history = _read(archive, ("sample_perf", "sample_svcg"), PERFORMANCE, PERFORMANCE_WIDTH)
    loans = loans.with_columns(_quarter(), _month_number("first_payment")).filter(
        pl.col("harp").fill_null("N") != "Y",
        # 분기가 끝나고 한참 뒤에 납부를 시작한 대출은 결과를 아는 때가 계획서에서 정한 것보다 늦다
        pl.col("first_payment") <= pl.col("quarter") * 3 + 3 + c.LATEST_FIRST_PAYMENT,
    )
    joined = loans.join(outcomes(history, loans), on="loan_id").sort("loan_id")  # 다시 돌려도 같은 순서가 되게 한다
    return joined.select("quarter", *c.OUTCOMES, *_numbers(), *_codes())


def outcomes(history: pl.DataFrame, loans: pl.DataFrame) -> pl.DataFrame:
    """월별 납입 기록에서 대출마다 부도와 조기 연체를 정한다. 알 수 없으면 비워 둔다.

    정상 납부로 돌아올 때까지 이어진 연체를 한 묶음으로 본다. 묶음 안에 납입 유예나 재난 표시가 있으면
    형편이 나빠서 밀린 것인지 알 수 없으므로 그 연체는 판정하지 않는다. 표시도 24개월(조기 연체는 6개월)
    안에 나온 것만 본다.
    """
    late, serious = pl.col("late_months") >= 1, pl.col("late_months") >= c.DEFAULT_STATUS
    first_months = pl.col("month") <= c.EARLY_MONTHS
    rows = (
        history.join(loans.select("loan_id", "first_payment"), on="loan_id")
        .select(
            "loan_id",
            (_month_number("period") - pl.col("first_payment") + 1).alias("month"),
            pl.col("status").cast(pl.Int32, strict=False).alias("late_months"),  # XX(모름)와 RA(압류)는 빈 값이 된다
            ((pl.col("status") == "RA") | pl.col("zero_balance").cast(pl.Int32, strict=False).is_in(LOSS_CODES))
            .fill_null(False)
            .alias("lost"),
            ((pl.col("assistance") == "F") | (pl.col("disaster") == "Y")).fill_null(False).alias("relief"),
        )
        .filter(pl.col("month").is_between(1, c.DEFAULT_MONTHS))
        .sort("loan_id", "month")
        .with_columns((pl.col("late_months") == 0).fill_null(False).cum_sum().over("loan_id").alias("spell"))
        .with_columns(
            (late & pl.col("relief")).any().over("loan_id", "spell").alias("excused"),
            (late & pl.col("relief") & first_months).any().over("loan_id", "spell").alias("excused_early"),
        )
    )
    return (
        rows.group_by("loan_id")
        .agg(
            ((serious & ~pl.col("excused")) | pl.col("lost")).any().alias("default"),
            (late & first_months & ~pl.col("excused_early")).any().alias("early"),
            (serious & pl.col("excused")).any().alias("excused"),
            ((late & first_months & pl.col("excused_early")).any() | ~first_months.any()).alias("early_unknown"),
        )
        .with_columns(pl.col("excused") & ~pl.col("default"))
        .with_columns(
            pl.when(~pl.col("excused")).then("default").alias("default"),
            pl.when(pl.col("early") | ~pl.col("early_unknown")).then("early").alias("early"),
        )
        .select("loan_id", pl.col(c.OUTCOMES).cast(pl.Int8))
    )


def relative_to_previous_quarter(loans: pl.DataFrame) -> pl.DataFrame:
    """금리와 대출 금액을 직전 분기 평균과 견준 값으로 바꾼다. 같은 분기의 평균은 심사할 때 알 수 없어 쓰지 않는다."""
    previous = loans.group_by(pl.col("quarter") + 1).agg(pl.col("rate", "upb").mean().name.prefix("previous_"))
    return (
        loans.join(previous, on="quarter", how="left", maintain_order="left")
        .with_columns(
            (pl.col("rate") - pl.col("previous_rate")).cast(pl.Float32).alias("rate_gap"),
            (pl.col("upb") / pl.col("previous_upb")).cast(pl.Float32).alias("upb_ratio"),
        )
        .select("quarter", *c.OUTCOMES, *c.FEATURES)
    )


def summary(loans: pl.DataFrame) -> pl.DataFrame:
    """연도별 대출 수, 부도율, 변수마다 비어 있는 비율. 저장소에 올려도 되는 집계다."""
    return (
        loans.group_by((pl.col("quarter") // 4).alias("year"))
        .agg(
            pl.len().alias("loans"),
            pl.col(c.OUTCOMES).mean().round(5),
            pl.col(c.FEATURES).null_count().truediv(pl.len()).round(4).name.prefix("missing_"),
        )
        .sort("year")
    )


def _read(archive: zipfile.ZipFile, prefixes: tuple[str, ...], columns: dict[int, str], width: int) -> pl.DataFrame:
    names = [name for name in archive.namelist() if Path(name).name.startswith(prefixes)]
    if len(names) != 1:
        raise ValueError(f"{archive.filename}: {' 또는 '.join(prefixes)} 파일이 하나여야 하는데 {len(names)}개입니다")
    data = archive.read(names[0])
    found = data[: data.find(b"\n")].count(b"|") + 1
    if found != width:
        raise ValueError(f"{names[0]}: 열이 {width}개여야 하는데 {found}개입니다. 파일 형식이 바뀌었는지 확인하세요")
    schema = {columns.get(i, f"unused_{i}"): pl.String for i in range(width)}
    table = pl.scan_csv(data, has_header=False, separator="|", quote_char=None, schema=schema)
    return table.select(columns.values()).collect()


def _month_number(column: str) -> pl.Expr:
    """YYYYMM을 이어진 달 번호로 바꾼다. 1을 더하면 다음 달이 된다."""
    value = pl.col(column).cast(pl.Int32, strict=False)
    return value // 100 * 12 + value % 100


def _quarter() -> pl.Expr:
    """대출 번호(예: F24Q10000001)에서 대출한 분기를 읽는다."""
    short_year = pl.col("loan_id").str.slice(1, 2).cast(pl.Int32)
    year = short_year + pl.when(short_year >= 99).then(1900).otherwise(2000)
    return (year * 4 + pl.col("loan_id").str.slice(4, 1).cast(pl.Int32) - 1).alias("quarter")


def _numbers() -> list[pl.Expr]:
    """숫자 변수. 모름을 뜻하는 숫자는 비워 둔다."""
    names = ("fico", "ltv", "cltv", "dti", "upb", "rate", "term", "mi", "units", "borrowers")
    values = {name: pl.col(name).cast(pl.Float32, strict=False) for name in names}
    values |= {name: values[name].replace(code, None) for name, code in MISSING.items()}
    # 2018년 1분기까지는 2가 두 명 이상이라는 뜻이라, 그 뒤의 3명 이상도 2로 맞춘다
    values["borrowers"] = values["borrowers"].clip(upper_bound=2)
    return list(values.values())


def _codes() -> list[pl.Expr]:
    """글자 변수를 번호로 바꾼다. 정해 두지 않은 글자는 모름으로 보고 비워 둔다."""
    return [
        pl.col(name).replace_strict({level: i for i, level in enumerate(levels)}, default=None, return_dtype=pl.Float32)
        for name, levels in c.CATEGORICAL.items()
    ]
