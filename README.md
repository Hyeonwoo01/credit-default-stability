# credit-default-stability

[![tests](https://github.com/Hyeonwoo01/credit-default-stability/actions/workflows/tests.yml/badge.svg)](https://github.com/Hyeonwoo01/credit-default-stability/actions/workflows/tests.yml)

예전에 학습한 부도 예측 모델을 버리지 않고 남겨 두면 더 오래 맞는지 확인하는 실험입니다.

- **계획:** [실험 계획서](docs/experiment_plan.md). 자료를 열기 전에 질문, 기간, 비교할 모델, 채택 기준을 정해 먼저 올렸습니다.
- **자료:** Freddie Mac [Single-Family Loan-Level Dataset](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset) 표본. 이용 조건에 따라 원본 자료와 대출별 표는 이 저장소에 올리지 않고, 집계한 결과만 올립니다.
- **결과:** 2026년 12월 28일에 마지막 기간(2017–2024년)을 한 번 평가했습니다. 예전 모델을 남겨 두고 평균 낸 LightGBM은 모든 대출로 해마다 다시 학습한 LightGBM보다 나았습니다. 하지만 점수표와 견주면 순위는 더 잘 맞혔어도 확률 기준을 넘지 못해서, 미리 정한 대로 점수표를 채택했습니다.
- **역할:** 무엇을 예측하고 어떤 자료를 쓸지 정하고, 합격 기준을 확정하고, 결과를 해석하는 일은 직접 했습니다. 코드는 Claude Code로 작성했습니다.

## 마지막 기간 결과

2017년 1분기부터 2024년 1분기까지의 대출 353,991건을 분기마다 예측한 결과입니다. 24개월 안에 부도난 대출은 1,851건(0.52%)입니다.

| 방식 | 분기별 Gini 평균 | 위험해 보이는 20%를 거절한 뒤의 부도율 | Brier |
| --- | --- | --- | --- |
| 시점별 LightGBM (같은 비중) | 0.536 | 0.247% | 0.005164 |
| 시점별 LightGBM (비중 조절) | 0.536 | 0.249% | 0.005162 |
| 최근 LightGBM (비교용) | 0.527 | 0.260% | 0.005174 |
| 무작위로 나눈 LightGBM (대조군) | 0.524 | 0.248% | 0.005167 |
| 누적 LightGBM | 0.522 | 0.252% | 0.005177 |
| **점수표 (채택)** | 0.521 | 0.259% | 0.005161 |

Gini는 부도난 대출을 더 위험하다고 줄 세운 정도여서 높을수록 좋고, Brier는 예측한 부도율과 실제 결과의 차이여서 낮을수록 좋습니다. Gini는 모든 방식이 검증 기간보다 0.10–0.12 낮습니다.

- **점수표를 채택한 이유:** LightGBM은 순위(Gini), 20%를 거절한 뒤의 부도율, 확률(Brier)에서 모두 점수표를 넘을 때만 쓰기로 했습니다. 시점별 LightGBM(같은 비중)은 Gini가 0.015 높고(95% 신뢰구간 0.006–0.024) 거절한 뒤의 부도율도 낮았지만, Brier가 0.000003 커서 확률 기준을 넘지 못했습니다. 차이가 작아도 결과를 본 뒤에 기준을 바꾸지 않았습니다.
- **예전 모델을 남긴 효과:** 시점별 LightGBM(같은 비중)은 누적 LightGBM을 세 기준에서 모두 넘었고, Gini는 0.014 높았습니다(0.009–0.019). 같은 대출을 무작위로 나눈 대조군보다도 0.012 높아서(0.006–0.019), 모델을 여러 개 평균 낸 효과만은 아니었습니다. 최근 LightGBM보다는 0.009 높았지만 신뢰구간이 0을 걸쳐서 확실하지 않습니다.
- **비중 조절:** 조기 연체를 보고 비중을 조절해도, 똑같은 비중으로 평균 낸 것보다 나아지지 않았습니다.
- **2022–2024년:** 계획대로 이 9개 분기는 따로도 봤습니다. 최근 LightGBM의 Gini 평균이 0.593으로 가장 낮았습니다. 시점별 LightGBM(같은 비중)은 0.618로 가장 높았지만 대조군도 0.617이어서, 시기별로 나눈 효과는 이 기간에 보이지 않았습니다.
- **부도율 수준:** 기간 전체로 보면 여섯 방식 모두 부도율을 실제(0.52%)보다 낮은 0.33–0.35%로 예측했습니다. 부도가 늘어난 2022–2024년에는 실제가 0.97%인데 예측은 0.32–0.39%였습니다. 결과를 아는 데 10분기가 걸려서, 부도율이 0.2–0.3%이던 예전 대출에 수준을 맞췄기 때문입니다.
- **알 수 없는 것:** 실행된 미국 주택담보대출만 봤습니다. 거절된 사람이 어떻게 됐을지, 국내 개인 신용대출에서도 같은 결과가 나올지는 알 수 없습니다([계획서](docs/experiment_plan.md#이-실험으로-알-수-없는-것)).

분기별 성적은 [final_by_quarter.csv](results/final_by_quarter.csv), 모델끼리 견준 결과는 [final.json](results/final.json)에 있습니다.

## 검증 기간 결과

2013년부터 2016년까지 분기마다 예측해 본 결과입니다. 24개월 안에 부도난 대출은 475건(0.28%)입니다.

| 방식 | 분기별 Gini 평균 | 위험해 보이는 20%를 거절한 뒤의 부도율 |
| --- | --- | --- |
| 시점별 LightGBM (같은 비중) | 0.653 | 0.111% |
| 최근 LightGBM (비교용) | 0.639 | 0.118% |
| 누적 LightGBM | 0.639 | 0.118% |
| 시점별 LightGBM (비중 조절) | 0.637 | 0.124% |
| 무작위로 나눈 LightGBM (대조군) | 0.622 | 0.124% |
| 점수표 | 0.621 | 0.120% |

- 예전 모델을 남겨 똑같은 비중으로 평균 낸 방식이 가장 높았습니다. 같은 대출을 무작위로 나눠 평균 낸 대조군은 낮아서, 모델을 여러 개 써서 좋아진 것은 아니었습니다.
- 다만 누적 LightGBM과의 차이(0.015)는 95% 신뢰구간이 0을 걸쳐서, 이 기간만으로는 확실하지 않았습니다.
- 설정값을 고른 기간이라 실제보다 좋게 나올 수 있어서, 어느 방식을 채택할지는 마지막 기간으로 정했습니다.

## 실행 방법

Python 3.12가 필요합니다. 먼저 Freddie Mac의 Clarity Data Intelligence에 가입하고, SFLLD Data Download에서 `sample_1999.zip`부터 `sample_2024.zip`까지 26개를 받습니다. 압축은 풀지 않습니다. 아래는 PowerShell 기준입니다.

```powershell
git clone https://github.com/Hyeonwoo01/credit-default-stability.git
cd credit-default-stability
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt

.venv\Scripts\python -m credit_stability prepare --raw "$HOME\Downloads"
.venv\Scripts\python -m credit_stability validate
.venv\Scripts\python -m credit_stability final --open
```

| 명령 | 하는 일 |
| --- | --- |
| `prepare` | 받은 파일을 대출별 한 줄로 합치고 부도와 조기 연체를 정합니다. 대출별 표는 `data/`에만 저장합니다. |
| `validate` | 검증 기간(2013–2016년)에서 LightGBM 설정값을 고르고 여섯 가지 방식을 확인합니다. |
| `final` | 마지막 기간(2017–2024년)을 평가하고 채택할 방식을 정합니다. 한 번 실행하면 다시 실행되지 않습니다. |

집계한 결과는 `results/`에 저장합니다.

## 코드 구성

| 파일 | 내용 |
| --- | --- |
| [config.py](credit_stability/config.py) | 계획서에서 정한 기간, 변수, 설정값 |
| [prepare.py](credit_stability/prepare.py) | 원본 파일 읽기, 부도와 조기 연체 정하기 |
| [models.py](credit_stability/models.py) | 점수표, LightGBM, 부도율 수준 맞추기, 시점별 모델의 비중 |
| [backtest.py](credit_stability/backtest.py) | 분기마다 그때 알 수 있던 결과만 써서 예측하기 |
| [evaluate.py](credit_stability/evaluate.py), [metrics.py](credit_stability/metrics.py) | 채점, 채택 기준 확인 |

## 시험

```powershell
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest
```

실제 자료는 저장소에 둘 수 없어서, 같은 형식의 가짜 자료를 만들어 시험합니다. 주로 아래를 확인합니다.

- 예측하는 분기에 알 수 없던 부도와 연체를 모두 뒤집어도 예측이 바뀌지 않는지
- 24개월째와 25개월째의 90일 연체, 납입 유예, 압류처럼 갈리기 쉬운 경우에 부도를 제대로 정하는지
- 유예 때문에 판정하지 않은 대출이 학습과 채점에 들어가지 않는지
- 세 가지 채택 기준 중 하나라도 넘지 못한 모델이 채택되지 않는지
- 마지막 기간이 두 번 열리지 않는지
