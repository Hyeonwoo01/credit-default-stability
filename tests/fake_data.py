"""Freddie Mac 표본과 같은 형식의 가짜 자료. 실제 자료는 저장소에 둘 수 없어 시험에만 쓴다."""

import zipfile
from pathlib import Path

import numpy as np

from credit_stability import config as c
from credit_stability.prepare import ORIGINATION, ORIGINATION_WIDTH, PERFORMANCE, PERFORMANCE_WIDTH


def origination_line(**values) -> str:
    base = {
        "fico": 740,
        "first_payment": 201502,
        "first_time": "N",
        "mi": 0,
        "units": 1,
        "occupancy": "P",
        "cltv": 80,
        "dti": 35,
        "upb": 200000,
        "ltv": 80,
        "rate": 4.0,
        "channel": "R",
        "property_type": "SF",
        "loan_id": "F15Q10000001",
        "purpose": "P",
        "term": 360,
        "borrowers": 2,
        "harp": "N",
    }
    return _line(base | values, ORIGINATION, ORIGINATION_WIDTH)


def performance_line(**values) -> str:
    base = {"loan_id": "F15Q10000001", "period": 201502, "status": "00"}
    return _line(base | values, PERFORMANCE, PERFORMANCE_WIDTH)


def write_zip(folder: Path, year: int, origination: list[str], performance: list[str]) -> Path:
    path = folder / f"sample_{year}.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(f"sample_orig_{year}.txt", "\n".join(origination) + "\n")
        archive.writestr(f"sample_perf_{year}.txt", "\n".join(performance) + "\n")
    return path


def write_all(folder: Path, loans_per_year: int, seed: int = 0) -> None:
    """1999년부터 2024년까지의 zip을 만든다. 신용점수가 낮고 담보 비율이 높을수록 부도가 잦다."""
    rng = np.random.default_rng(seed)
    for year in range(c.FIRST_YEAR, c.LAST_YEAR + 1):
        origination, performance = [], []
        for i in range(loans_per_year):
            q = i % 4 + 1
            loan_id = f"F{year % 100:02d}Q{q}{i:07d}"
            first = year * 12 + q * 3 + 1  # 분기가 끝나고 두 달 뒤 (0부터 세는 달)
            fico, ltv = int(rng.integers(600, 820)), int(rng.integers(50, 98))
            boom = 1.0 if 2005 <= year <= 2008 else 0.0
            odds = -3.0 - (fico - 700) / 45 + (ltv - 75) / 25 + boom
            fails = rng.random() < 1 / (1 + np.exp(-odds))
            month_of_default = int(rng.integers(4, 23)) if fails else 99
            origination.append(
                origination_line(
                    loan_id=loan_id,
                    first_payment=_period(first),
                    fico=fico if i % 50 else 9999,
                    ltv=ltv,
                    cltv=ltv,
                    dti=int(rng.integers(15, 50)),
                    rate=round(8 - (year - 1999) * 0.2 + rng.normal(0, 0.3), 3),
                    upb=int(rng.integers(50, 500)) * 1000,
                    purpose=str(rng.choice(["P", "C", "N"])),
                    occupancy=str(rng.choice(["P", "I", "S"], p=[0.9, 0.07, 0.03])),
                    borrowers=int(rng.integers(1, 3)),
                    harp="Y" if i % 97 == 0 and year == 2012 else "N",
                )
            )
            for month in range(1, 27):
                late = max(0, month - month_of_default + 1)
                performance.append(
                    performance_line(loan_id=loan_id, period=_period(first + month - 1), status=f"{min(late, 99):02d}")
                )
        write_zip(folder, year, origination, performance)


def _line(values: dict, columns: dict[int, str], width: int) -> str:
    cells = [""] * width
    for index, name in columns.items():
        cells[index] = str(values.get(name, ""))
    return "|".join(cells)


def _period(month: int) -> int:
    return month // 12 * 100 + month % 12 + 1
