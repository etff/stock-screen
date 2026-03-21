# Quant Stock Screener v3.0

KOSPI 100 + NASDAQ 100 종목을 대상으로 기술적 지표 기반 매수 시그널을 스크리닝하는 퀀트 도구입니다.

## 특징

### 기본 지표 (9개)
| 지표 | 설명 |
|------|------|
| 거래량 급증 | 20일 평균 대비 2배 이상 거래량 |
| 골든크로스 5/20 | 5일선이 20일선 상향 돌파 |
| 골든크로스 20/60 | 20일선이 60일선 상향 돌파 |
| RSI 반등 | RSI 30 이하에서 반등 |
| MACD 크로스오버 | MACD 히스토그램 음→양 전환 |
| 볼린저 반등 | 하단밴드 터치 후 복귀 |
| OBV 상승추세 | 10일 OBV 선형회귀 기울기 양수 |
| 스토캐스틱 크로스 | %K가 %D를 과매도 구간에서 상향돌파 |
| 기관/외인 순매수 | 5일 누적 순매수 (KOSPI 전용) |

### v3.0 프로 보강 기법 (6개)
| 기법 | 설명 |
|------|------|
| 레짐 감지 | ADX + 200MA로 BULL/BEAR/RANGING 판별, 레짐별 가중치 동적 조절 |
| 상대강도 (RS) | 종목 60일 수익률을 지수 대비 비교, RS < 0.8이면 점수 페널티 |
| 변동성 조정 | 연환산 변동성 기반 점수 조정 (고변동 페널티, 저변동 보너스) |
| 멀티타임프레임 | 일봉/주봉 추세 정합성 확인 (정합 +10%, 불일치 -20%) |
| 모멘텀 품질 | 거래량 뒷받침 + RSI 다이버전스 체크 |
| 낙하 칼날 필터 | 하락추세(20MA < 60MA)에서 RSI/볼린저 반등 신호 차단 |

### 기타 기능
- **시장 컨텍스트**: VIX + 지수 추세 기반 점수 보정
- **신선도 감쇠**: 시그널 발생 시점에 따라 점수 자동 감쇠 (오늘 100% → 3일전 40%)
- **복합 신호 보너스**: 거래량+MACD, RSI+스토캐스틱 등 동시 발생 시 가산점
- **캐시**: OHLCV 데이터를 로컬 캐시하여 반복 실행 시 속도 향상 (3일 후 자동 삭제)
- **병렬 수집**: ThreadPoolExecutor로 종목 데이터 병렬 수집 (KOSPI 5스레드, NASDAQ 10스레드)
- **백테스트 리스크 지표**: 승률, 샤프 비율, MDD 자동 출력
- **동적 종목 리스트**: pykrx 시가총액 상위 종목 자동 로드 (`--dynamic-list`)

## 설치

```bash
# 저장소 클론
git clone https://github.com/<your-username>/quant-screener.git
cd quant-screener

# 가상환경 생성 및 활성화
python3 -m venv .venv
source .venv/bin/activate

# 의존성 설치
pip install -r requirements.txt
```

### 의존성
- `pykrx` — KOSPI 주가 데이터
- `yfinance` — NASDAQ 주가 데이터 + VIX
- `ta` — 기술적 지표 라이브러리
- `pandas`, `numpy` — 데이터 처리
- `requests`, `beautifulsoup4` — 네이버 금융 기관/외인 데이터 스크래핑
- `pytest` — 유닛 테스트 (개발용)

## 사용법

### 기본 실행 (KOSPI + NASDAQ 상위 10종목)

```bash
python screener.py
```

### 시장 선택

```bash
python screener.py --market KOSPI     # KOSPI만
python screener.py --market NASDAQ    # NASDAQ만
python screener.py --market ALL       # 양쪽 (기본값)
```

### 상위 N개 / 최소 신호 수

```bash
python screener.py --top 20              # 상위 20개
python screener.py --min-signals 3       # 3개 이상 신호가 켜진 종목만
```

### 상세 출력

```bash
python screener.py --detail    # 종목별 각 지표 신호 상태 표시
```

### CSV 저장

```bash
python screener.py --output results.csv
```

### 캐시 무시

```bash
python screener.py --no-cache    # 새로 데이터 수집
```

### 백테스팅

과거 N 거래일 전 시점에서 스크리닝 → 이후 5/10/20일 수익률 계산:

```bash
python screener.py --backtest 20     # 20거래일 전 시뮬레이션
python screener.py --backtest 80     # 80거래일 전 시뮬레이션
```

### v2.0 호환 모드

v3.0 보강 기법을 끄고 v2.0 기본 지표로만 실행:

```bash
python screener.py --no-enhance
```

### 상세 로그 (verbose)

```bash
python screener.py -v              # 또는 --verbose
```

### 동적 종목 리스트 (KOSPI)

pykrx에서 시가총액 상위 종목을 실시간으로 가져옵니다 (실패 시 하드코딩 폴백):

```bash
python screener.py --market KOSPI --dynamic-list
```

### 유닛 테스트

```bash
python -m pytest test_indicators.py -v
```

### 옵션 조합 예시

```bash
# KOSPI만 상위 5개, 상세, CSV 저장
python screener.py --market KOSPI --top 5 --detail --output kospi.csv

# NASDAQ 백테스트 60일, v2 vs v3 비교
python screener.py --market NASDAQ --backtest 60
python screener.py --market NASDAQ --backtest 60 --no-enhance
```

## 출력 예시

```
============================================================
  퀀트 주식 스크리너 v3.0
  실행 시각: 2026-03-21 09:00:00
  시장: ALL | 상위: 10개 | 최소 신호: 2개
  모드: v3.0 강화 (레짐감지/상대강도/변동성/멀티타임프레임/모멘텀품질)
============================================================

  [KOSPI] 지수 추세: 하락 | VIX: 23.5 | 보정계수: 0.80

 Rank | Market | Ticker   | Name                 | Score | Signals | Regime  |        Close
    1 | KOSPI  | 005930   | 삼성전자             |  78.3 |   7/10  | BULL    |       62,500
    2 | NASDAQ | NVDA     | NVIDIA Corporation   |  72.1 |   6/9   | BULL    |      875.32
  ...
```

## 프로젝트 구조

```
├── screener.py            # 메인 CLI + 스크리닝 오케스트레이션
├── indicators.py          # 기술적 지표 계산 및 스코어링 엔진
├── fetcher.py             # 데이터 수집 + 캐싱 + 시장 컨텍스트 + 배치
├── formatter.py           # 콘솔 출력 + CSV + 백테스트 리스크 지표
├── test_indicators.py     # 유닛 테스트 (pytest)
├── run_all_backtests.py   # v2 vs v3 전체 기간 백테스트 비교 스크립트
└── requirements.txt       # Python 의존성
```

## CLI 옵션 전체

| 옵션 | 기본값 | 설명 |
|------|--------|------|
| `--market` | `ALL` | 스크리닝 대상 (`KOSPI`, `NASDAQ`, `ALL`) |
| `--top` | `10` | 상위 N개 종목 출력 |
| `--min-signals` | `2` | 최소 활성 신호 개수 |
| `--detail` | off | 종목별 지표 상세 출력 |
| `--output` | - | 결과 CSV 파일 경로 |
| `--no-cache` | off | 캐시 무시 |
| `--backtest` | `0` | N거래일 전 시점 백테스팅 |
| `--no-enhance` | off | v2.0 호환 모드 |
| `-v`, `--verbose` | off | 상세 로그 출력 |
| `--dynamic-list` | off | KOSPI 동적 종목 리스트 사용 |

## 면책 조항

이 도구는 학습 및 연구 목적으로 제작되었습니다. 투자 판단의 근거로 사용하지 마세요. 모든 투자 결정과 그에 따른 손익은 본인의 책임입니다.

## License

MIT
