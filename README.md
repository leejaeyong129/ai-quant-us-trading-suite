# AI Quant US Stock & ETF Trading Suite

미국 대표 지수 ETF 및 빅테크 6종목(`SPY`, `QQQ`, `NVDA`, `AAPL`, `MSFT`, `GOOGL`)을 대상으로 **서로 다른 3가지 철학의 PyTorch 딥러닝 퀀트 트레이딩 봇**을 **100% 동일한 시장·자본·수수료·슬리피지 환경**에서 전진 분석(Purged Expanding-Window Walk-Forward)으로 학습·검증하고, **Alpaca Markets API v2**를 통해 모의투자(Paper) 및 실전매매(Live) 브래킷 주문까지 자동 실행하는 통합 AI 퀀트 프레임워크입니다.

---

## 1. 동일 환경 벤치마크 조건 (Zero Look-Ahead & Fair Comparison)

과적합(Overfitting)과 미래 참조(Look-ahead bias)를 원천 차단하기 위해 3개 봇 모두 동일한 시계열 검증 규칙을 따릅니다.

| 항목 | 설정값 |
| :--- | :--- |
| **대상 유니버스** | `SPY`, `QQQ`, `NVDA`, `AAPL`, `MSFT`, `GOOGL` (미국 대형 ETF 및 빅테크 6종목) |
| **전체 학습 데이터** | `2016-01-04` ~ `2026-12-29` (수정주가·배당 반영 일봉 2,763거래일, 31개 인과적 피처) |
| **Out-of-Sample 검증 구간** | **`2022-01-01` ~ `2026-12-29` (약 5년: 2022 하락장 + 2023 회복장 + 2024~2026 상승·변동성 구간)** |
| **전진 학습 (Walk-Forward)** | 연 단위 확장 윈도우 재학습 (`2022`, `2023`, `2024`, `2025~2026` 4개 Fold × 3-Seed 딥러닝 앙상블 = 봇당 12개 모델) |
| **데이터 누수 차단 (Purging)** | 학습/검증 경계에서 보유 만기(`horizon_days`)만큼 미래 라벨 구간을 완전히 제거(Purging) 및 학습 폴드 기준 `StandardScaler` 적용 |
| **초기 자본 및 포지션 한도** | `$100,000` / 최대 동시 보유 `4종목` / 종목당 최대 비중 `25%` (무레버리지 현금 계정) |
| **체결 및 거래 비용** | `Close[t]` 시그널 발생 → 익일 `Open[t+1]` 진입 / 편도 수수료 `2 bps` + 슬리피지 `5 bps` (왕복 `0.14%` 비용 차감) |

---

## 2. 3종 딥러닝 프로그램 아키텍처 및 5년 실증 성과 비교 (2022~2026 OOS)

| 지표 | **Bot 2: 초보수적 고승률 AI**<br>(`bot2_high_winrate.py`) | **Bot 1: 리스크·수익 균형 AI**<br>(`bot1_balanced_quant.py`) | **Bot 3: 모멘텀·추세추종 AI**<br>(`bot3_trend_momentum.py`) | `SPY` 단순 보유<br>(Buy & Hold) |
| :--- | :---: | :---: | :---: | :---: |
| **딥러닝 신경망** | **3-Block Dilated SE-TCN**<br>(인과적 확장 합성곱 + 채널 어텐션) | **2-Layer BiGRU + Self-Attention**<br>(양방향 GRU + 시계열 어텐션) | **2-Layer Transformer Encoder**<br>(30일 시퀀스 셀프 어텐션) | 패시브 인덱스 |
| **승률 (Win Rate)** | **75.83%** (1위) | **61.21%** (2위) | **47.92%** | - |
| **최대 낙폭 (MDD)** | **-5.69%** (최저 리스크) | **-11.75%** | **-16.03%** | -24.50% |
| **누적 수익률** | **+12.98%** (`$112,981`) | **+32.28%** (`$132,280`) | **+58.21%** (`$158,206`) | +64.70% |
| **연평균 수익률 (CAGR)** | +2.49% | +5.79% | +9.67% | +10.60% |
| **샤프 지수 (Sharpe)** | **0.772** | **0.748** | **0.843** (1위) | 0.660 |
| **수익 팩터 (Profit Factor)** | **1.579** | **1.345** | **1.674** (1위) | - |
| **평균 손익비 (Payoff)** | 0.51 : 1 (`+2.00% / -3.88%`) | 0.86 : 1 (`+3.48% / -4.05%`) | **1.97 : 1** (`+10.57% / -5.38%`) | - |
| **총 거래 횟수 (평균 보유)** | 120회 (4.7일) | 214회 (7.7일) | 96회 (24.2일) | 1회 |
| **리스크·승률 종합 점수** | **63.47 / 100 (추천 1위)** | **52.41 / 100** | **51.65 / 100** | - |

### 연도별 수익률 비교 (2022 하락장 방어력 검증)

| 연도 | 시장 환경 | **Bot 2 (고승률 SE-TCN)** | **Bot 1 (균형 BiGRU)** | **Bot 3 (추세 Transformer)** | `SPY` (Buy & Hold) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **2022** | 금리 인상기 대하락장 | **0.00%** (완벽 방어) | **-2.81%** | -9.71% | -18.65% |
| **2023** | AI 반등 및 회복장 | +7.06% | **+33.19%** | +21.07% | +26.18% |
| **2024** | 대형 기술주 강세장 | +3.49% | +11.08% | **+30.62%** | +24.89% |
| **2025** | 변동성 동반 상승장 | +1.99% | +0.02% | **+11.92%** | +17.72% |
| **2026** | 고점 순환매 구간 | **-0.02%** | -8.02% | -1.00% | +9.11% |

---

## 3. 전략 추천 가이드: 어떤 봇을 써야 할까?

1. **리스크(원금 방어) + 고승률을 둘 다 최우선으로 챙기고 싶다면 → `Bot 2 (bot2_high_winrate.py)` 강력 추천**
   - **승률 `75.83%`** (종목별 `NVDA 87.5%`, `QQQ 87.0%`, `SPY 75.8%`)와 **최대 낙폭(MDD) `-5.69%`**를 동시에 달성했습니다.
   - 2022년 나스닥·S&P 폭락장에서 섣부른 저점 매수를 차단해 **`0.00%` 손실**로 원금을 완벽히 지켰고, 수익 팩터(`1.58`)와 샤프 지수(`0.772`) 모두 시장(`SPY 0.66`)을 앞섭니다.
   - 다만 확실한 상승 추세 내 과매도 눌림목 상위 고확률 타점만 선별 진입하고 짧게 익절(`+1.05 ATR`)하므로 현금 비중이 높아 누적 수익률(`+12.98%`)은 보수적입니다.
2. **60%대 안정적 승률과 더 높은 계좌 성장성을 함께 원한다면 → `Bot 1 (bot1_balanced_quant.py)`**
   - **승률 `61.21%`**, **MDD `-11.75%`**(`SPY`의 절반 이하)로 심리적 안정감을 유지하면서 Bot 2보다 **2.5배 높은 누적 수익(`+32.28%`)**을 거두었습니다.
3. **승률보다 큰 추세 수익(손익비)을 노린다면 → `Bot 3 (bot3_trend_momentum.py)`**
   - 승률은 `47.92%`이지만 평균 수익 거래가 `+10.57%`(손익비 `1.97:1`)에 달해 **최고 누적 수익(`+58.21%`)과 최고 샤프 지수(`0.843`)**를 달성했습니다.
   - 실전 팁: 계좌의 절반은 **`Bot 2`(고승률 단기 스나이퍼)**, 절반은 **`Bot 3`(장기 추세 추종)**으로 분산 운용하면 높은 체감 승률과 우상향 수익성을 동시에 얻을 수 있습니다.

---

## 4. 설치 및 실행 방법

### 환경 설치

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple -r requirements.txt
```

### 3종 딥러닝 봇 개별 실행 또는 통합 벤치마크 실행

```bash
# 개별 프로그램 단독 학습 및 Walk-Forward 백테스트
python bot1_balanced_quant.py
python bot2_high_winrate.py
python bot3_trend_momentum.py

# 3종 통합 동일 환경 벤치마크 실행 (results/benchmark_summary.json 생성)
python run_benchmark.py
```

### Alpaca Markets API 미국주식 모의투자(Paper) / 실전매매(Live) 자동 실행

1. [Alpaca Markets](https://app.alpaca.markets/)에서 무료 Paper Trading(또는 Live) API 키를 발급받아 `.env` 파일을 설정합니다.

```bash
cp .env.example .env
# .env 파일 내 ALPACA_API_KEY, ALPACA_SECRET_KEY 입력
```

2. 원하는 봇(`recommended`, `bot1`, `bot2`, `bot3`)을 선택해 자동매매를 실행합니다. 모든 진입 주문은 서버 측 **OTOCO 브래킷 주문(진입 + 지정가 익절 + 역지정가 손절)** 및 **일일 최대 손실 서킷브레이커(`DAILY_MAX_LOSS_PCT=3%`)**로 보호됩니다.

```bash
# 1) API 키 없이 안전한 주문 페이로드 시뮬레이션 (Dry-Run)
python run_live_bot.py --bot recommended --dry-run

# 2) Alpaca 모의투자(Paper) 계좌 실시간 주문 실행
python run_live_bot.py --bot bot2 --mode paper --refresh-data

# 3) 24시간 주기 상시 자동매매 데몬 모드
python run_live_bot.py --bot bot2 --mode paper --loop --interval-hours 24

# 4) 실전 계좌(Live) 실행 (실수 방지를 위해 --confirm-live 플래그 필수)
python run_live_bot.py --bot bot2 --mode live --confirm-live --refresh-data
```

### 단위 테스트 및 미래 데이터 누수(Causality) 검증

```bash
pytest -v
```

---

## 5. 디렉터리 구조

```text
ai-quant-us-trading-suite/
├── bot1_balanced_quant.py      # 프로그램 1: BiGRU + Self-Attention 리스크·수익 균형 봇
├── bot2_high_winrate.py        # 프로그램 2: Dilated SE-TCN 초보수적 고승률 평균회귀 봇
├── bot3_trend_momentum.py      # 프로그램 3: Transformer Encoder 모멘텀·추세추종 봇
├── run_benchmark.py            # 3종 봇 동일 조건 Walk-Forward 벤치마크 및 최적 봇 추천기
├── run_live_bot.py             # Alpaca 모의/실전 자동매매 CLI 실행기
├── quant_core/
│   ├── config.py               # 공통 유니버스, 수수료, 슬리피지, 자본금 설정
│   ├── data_loader.py          # Yahoo Finance HTTP/2 수정주가 일봉 로더 및 캐시
│   ├── features.py             # 31개 인과적 기술·변동성·시장국면 피처 & Purged 시퀀스 생성기
│   ├── trainer.py              # 폴드별 누수 없는 시퀀스 스케일러 & PyTorch 앙상블 학습기
│   ├── backtester.py           # 공통 이벤트 기반 멀티자산 포트폴리오 백테스터
│   └── broker_alpaca.py        # Alpaca v2 REST 브래킷 주문 & 일일 손실 서킷브레이커 모듈
├── results/                    # 2022-2026 Walk-Forward 실증 결과 및 거래 로그 JSON
└── tests/
    └── test_suite.py           # 인과성(Zero Look-Ahead), Purging, 백테스터 회계, 브로커 안전장치 테스트
```

> **면책 조항 (Disclaimer)**: 본 소프트웨어는 퀀트 리서치 및 알고리즘 트레이딩 교육·검증 목적으로 제작되었습니다. 과거의 Walk-Forward 백테스트 성과가 미래의 실전 수익을 보장하지 않으며, 실전 계좌(`--mode live`) 연동 전 반드시 충분한 기간 동안 모의투자(`--mode paper`)로 슬리피지와 체결 동작을 검증하시기 바랍니다.
