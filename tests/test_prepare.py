import pytest

from credit_stability import config as c
from credit_stability import prepare

from .fake_data import origination_line, performance_line, write_zip


def label(tmp_path, rows: list[dict]) -> dict:
    """첫 납부가 2015년 2월인 대출 하나를 읽어 부도, 조기 연체, 유예로 빠진 부도를 돌려준다."""
    path = write_zip(tmp_path, 2015, [origination_line()], [performance_line(**row) for row in rows])
    loan = prepare.read_year(path).row(0, named=True)
    return {name: loan[name] for name in c.OUTCOMES}


def history(*statuses: str) -> list[dict]:
    """첫 납부 달부터 한 달에 하나씩 연체 상태를 적은 기록."""
    months = range(2015 * 12 + 1, 2015 * 12 + 1 + len(statuses))
    return [{"period": month // 12 * 100 + month % 12 + 1, "status": status} for month, status in zip(months, statuses)]


def test_90_days_late_by_month_24_is_default(tmp_path):
    assert label(tmp_path, history(*["00"] * 21, "01", "02", "03"))["default"] == 1
    assert label(tmp_path, history(*["00"] * 22, "01", "02", "03"))["default"] == 0


def test_30_days_late_by_month_6_is_early(tmp_path):
    assert label(tmp_path, history(*["00"] * 5, "01", "00"))["early"] == 1
    assert label(tmp_path, history(*["00"] * 6, "01", "00"))["early"] == 0


@pytest.mark.parametrize("flag", [{"assistance": "F"}, {"disaster": "Y"}])
def test_relief_leaves_the_whole_late_spell_unjudged(tmp_path, flag):
    rows = history("00", "01", "02", "03", "04", "00")
    rows[2] |= flag
    assert label(tmp_path, rows) == {"default": None, "early": None, "excused": 1}


def test_a_new_late_spell_after_recovery_counts(tmp_path):
    rows = history("00", "01", "00", "00", "00", "00", "00", "01", "02", "03")
    rows[1]["disaster"] = "Y"
    assert label(tmp_path, rows) == {"default": 1, "early": None, "excused": 0}


def test_relief_flag_while_paying_on_time_excuses_nothing(tmp_path):
    rows = history("00", "00", "01", "02", "03")
    rows[1]["disaster"] = "Y"
    assert label(tmp_path, rows) == {"default": 1, "early": 1, "excused": 0}


def test_early_outcome_ignores_relief_that_came_later(tmp_path):
    """6개월이 지난 뒤에 나온 표시는 조기 연체를 정할 때 아직 모르는 정보다."""
    rows = history("00", "00", "00", "00", "01", "02", "03", "04")
    rows[7]["assistance"] = "F"
    assert label(tmp_path, rows) == {"default": None, "early": 1, "excused": 1}


def test_short_delay_during_relief_is_not_default(tmp_path):
    rows = history(*["00"] * 8, "01", "02", "00")
    rows[9]["assistance"] = "F"
    assert label(tmp_path, rows) == {"default": 0, "early": 0, "excused": 0}


def test_early_outcome_is_unknown_without_records_in_the_first_6_months(tmp_path):
    assert label(tmp_path, history(*["00"] * 12)[8:]) == {"default": 0, "early": None, "excused": 0}


@pytest.mark.parametrize("end", [{"status": "RA"}, {"status": "02", "zero_balance": "03"}])
def test_foreclosure_or_charge_off_is_default_even_with_relief(tmp_path, end):
    rows = history(*["00"] * 8, "01", "02", "02")
    rows[9]["assistance"] = "F"
    rows[10] |= end
    assert label(tmp_path, rows)["default"] == 1


def test_early_payoff_is_not_default(tmp_path):
    rows = history(*["00"] * 9)
    rows[8]["zero_balance"] = "01"
    assert label(tmp_path, rows) == {"default": 0, "early": 0, "excused": 0}


def test_unknown_values_become_empty(tmp_path):
    path = write_zip(tmp_path, 2015, [origination_line(fico=9999, dti=999, channel="9")], [performance_line()])
    loan = prepare.read_year(path).row(0, named=True)
    assert loan["fico"] is None and loan["dti"] is None and loan["channel"] is None
    assert loan["ltv"] == 80 and loan["purpose"] == c.CATEGORICAL["purpose"].index("P")
    assert loan["quarter"] == c.quarter(2015, 1)


@pytest.mark.parametrize("change", [{"harp": "Y"}, {"first_payment": 201508}])
def test_harp_and_late_starting_loans_are_dropped(tmp_path, change):
    other = {"loan_id": "F15Q10000002"}
    path = write_zip(
        tmp_path,
        2015,
        [origination_line(), origination_line(**other, **change)],
        [performance_line(), performance_line(**other, period=201508)],
    )
    assert prepare.read_year(path).height == 1


def test_another_file_layout_is_refused(tmp_path):
    path = write_zip(tmp_path, 2015, [origination_line() + "|"], [performance_line()])
    with pytest.raises(ValueError, match="31개여야"):
        prepare.read_year(path)


def test_missing_files_are_named(tmp_path):
    with pytest.raises(FileNotFoundError, match="sample_2001.zip"):
        prepare.build(tmp_path, 2001, 2001)


def test_rate_and_amount_are_compared_with_the_previous_quarter(tmp_path):
    loans = [("F15Q10000001", 4.0, 100_000), ("F15Q10000002", 5.0, 300_000), ("F15Q20000003", 5.0, 100_000)]
    write_zip(
        tmp_path,
        2015,
        [origination_line(loan_id=loan_id, rate=rate, upb=upb) for loan_id, rate, upb in loans],
        [performance_line(loan_id=loan_id) for loan_id, _, _ in loans],
    )
    table = prepare.build(tmp_path, 2015, 2015, log=lambda _: None)
    assert table["rate_gap"].to_list() == [None, None, 0.5]
    assert table["upb_ratio"].to_list() == [None, None, 0.5]


def test_borrower_count_means_the_same_before_and_after_2018(tmp_path):
    lines = [origination_line(loan_id=f"F15Q1000000{n}", borrowers=n) for n in (1, 2, 3)]
    path = write_zip(tmp_path, 2015, lines, [performance_line(loan_id=f"F15Q1000000{n}") for n in (1, 2, 3)])
    assert prepare.read_year(path)["borrowers"].to_list() == [1, 2, 2]


def test_table_covers_the_planned_quarters_without_loan_ids(table):
    assert table["quarter"].min() == c.quarter(1999, 1) and table["quarter"].max() == c.quarter(2024, 1)
    assert table.columns == ["quarter", *c.OUTCOMES, *c.FEATURES]


def test_summary_shows_rates_and_missing_share_by_year(table):
    rows = prepare.summary(table)
    assert rows["year"].to_list() == list(range(1999, 2025))
    assert rows["missing_fico"][5] == pytest.approx(0.02, abs=0.005)
