"""실험 계획서(docs/experiment_plan.md)에서 정한 값. 결과를 본 뒤에는 바꾸지 않는다."""

FIRST_YEAR, LAST_YEAR = 1999, 2024  # 2024년은 1분기만 씀

DEFAULT_MONTHS, DEFAULT_STATUS = 24, 3  # 부도: 24개월 안에 90일 이상 연체 (3은 90일에서 119일)
EARLY_MONTHS = 6  # 조기 연체: 6개월 안에 30일 이상 연체
DEFAULT_LAG, EARLY_LAG = 10, 4  # 대출한 분기로부터 결과를 알게 될 때까지(분기)
LATEST_FIRST_PAYMENT = 4  # 분기가 끝나고 이 달수 안에 납부를 시작해야 위의 시차가 맞는다
OUTCOMES = ("default", "early", "excused")  # 부도, 조기 연체, 유예나 재난으로 부도에서 빠진 대출

RECENT_QUARTERS = 12  # 최근 LightGBM이 학습하는 기간
LEVEL_QUARTERS = 4  # 부도율 수준을 맞추는 기간
WEIGHT_QUARTERS = 4  # 시점별 모델의 비중을 정하는 기간
BLOCKS = ((1999, 2001), (2002, 2004), (2005, 2007), (2008, 2010), (2011, 2013), (2014, 2016), (2017, 2019))

METHODS = {
    "scorecard": "점수표",
    "pooled": "누적 LightGBM",
    "recent": "최근 LightGBM",
    "weighted": "시점별 LightGBM",
    "equal": "시점별 LightGBM (같은 비중)",
}
GRID = tuple({"num_leaves": leaves, "num_trees": trees} for leaves in (15, 31) for trees in (200, 400))
MIN_IV = 0.02
REJECT_SHARE = 0.2
BOOTSTRAP_BLOCK, BOOTSTRAP_DRAWS = 4, 10_000
SEED = 42

# 금리와 대출 금액은 해마다 크게 달라 시기를 알려 주므로, 직전 분기 평균과 견준 값으로 바꿔 쓴다
NUMERIC = ("fico", "ltv", "cltv", "dti", "upb_ratio", "rate_gap", "term", "mi", "units", "borrowers")
CATEGORICAL = {
    "first_time": ("Y", "N"),
    "occupancy": ("P", "I", "S"),
    "property_type": ("SF", "PU", "CO", "MH", "CP"),
    "purpose": ("P", "C", "N", "R"),
    "channel": ("R", "B", "C", "T"),
}
FEATURES = NUMERIC + tuple(CATEGORICAL)
DIRECTION = {"fico": -1, "ltv": 1, "cltv": 1, "dti": 1, "rate_gap": 1}  # 1: 값이 클수록 위험


def quarter(year: int, q: int) -> int:
    """분기를 이어진 정수로 바꾼다. 1을 더하면 다음 분기가 된다."""
    return year * 4 + q - 1


def quarter_name(index: int) -> str:
    return f"{index // 4}Q{index % 4 + 1}"


VALIDATION = (quarter(2013, 1), quarter(2016, 4))
FINAL = (quarter(2017, 1), quarter(2024, 1))
