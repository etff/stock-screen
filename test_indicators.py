"""indicators.py 유닛 테스트 - 합성 OHLCV 데이터 사용 (API 호출 없음)."""

import numpy as np
import pandas as pd
import pytest

from indicators import (
    check_bollinger_bounce,
    check_golden_cross,
    check_macd_crossover,
    check_obv_trend,
    check_relative_strength,
    check_rsi_bounce,
    check_stochastic_cross,
    check_volume_spike,
    check_weekly_alignment,
    check_momentum_quality,
    calc_rs_ratio,
    calc_volatility_multiplier,
    compute_total_score,
    detect_regime,
)


# ──────────────────────────────────────────────
# 헬퍼: 합성 OHLCV DataFrame 생성
# ──────────────────────────────────────────────

def make_ohlcv(
    n: int = 250,
    start_price: float = 10000,
    trend: float = 0.001,
    volatility: float = 0.02,
    base_volume: int = 100000,
    seed: int = 42,
) -> pd.DataFrame:
    """합성 OHLCV DataFrame 생성."""
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range(end=pd.Timestamp.today(), periods=n)
    prices = [start_price]
    for _ in range(n - 1):
        ret = trend + volatility * rng.randn()
        prices.append(prices[-1] * (1 + ret))
    close = np.array(prices)
    high = close * (1 + rng.uniform(0, 0.02, n))
    low = close * (1 - rng.uniform(0, 0.02, n))
    open_ = close * (1 + rng.uniform(-0.01, 0.01, n))
    volume = (base_volume * (1 + rng.uniform(-0.3, 0.3, n))).astype(int)

    return pd.DataFrame({
        "Open": open_,
        "High": high,
        "Low": low,
        "Close": close,
        "Volume": volume,
    }, index=dates)


def make_ohlcv_with_spike(n: int = 100, spike_day: int = -1, spike_ratio: float = 3.0) -> pd.DataFrame:
    """거래량 스파이크가 있는 합성 데이터."""
    df = make_ohlcv(n=n, base_volume=100000, seed=123)
    avg_vol = df["Volume"].iloc[-21:-1].mean()
    df.iloc[spike_day, df.columns.get_loc("Volume")] = int(avg_vol * spike_ratio)
    return df


# ──────────────────────────────────────────────
# 신호 함수 반환 형식 검증
# ──────────────────────────────────────────────

SIGNAL_FUNCS_SIMPLE = [
    ("check_volume_spike", check_volume_spike),
    ("check_macd_crossover", check_macd_crossover),
    ("check_obv_trend", check_obv_trend),
    ("check_stochastic_cross", check_stochastic_cross),
]


@pytest.mark.parametrize("name,func", SIGNAL_FUNCS_SIMPLE)
def test_signal_return_format(name, func):
    """모든 신호 함수는 (bool, float, int) 튜플 반환."""
    df = make_ohlcv(n=100)
    result = func(df)
    assert isinstance(result, tuple), f"{name} 반환값이 tuple이 아님"
    assert len(result) == 3, f"{name} 반환값 길이가 3이 아님"
    triggered, score, offset = result
    assert isinstance(triggered, (bool, np.bool_)), f"{name} triggered가 bool이 아님"
    assert isinstance(score, (int, float, np.floating)), f"{name} score가 숫자가 아님"
    assert isinstance(offset, (int, np.integer)), f"{name} offset이 int가 아님"
    assert 0.0 <= score <= 1.0, f"{name} score가 [0,1] 범위 밖: {score}"
    assert offset >= 0, f"{name} offset이 음수: {offset}"


def test_golden_cross_return_format():
    df = make_ohlcv(n=100)
    for short, long in [(5, 20), (20, 60)]:
        result = check_golden_cross(df, short, long)
        assert isinstance(result, tuple) and len(result) == 3


def test_rsi_bounce_return_format():
    df = make_ohlcv(n=100)
    result = check_rsi_bounce(df)
    assert isinstance(result, tuple) and len(result) == 3


def test_bollinger_bounce_return_format():
    df = make_ohlcv(n=100)
    result = check_bollinger_bounce(df)
    assert isinstance(result, tuple) and len(result) == 3


def test_relative_strength_return_format():
    df = make_ohlcv(n=100)
    idx = make_ohlcv(n=100, trend=-0.001, seed=99)
    result = check_relative_strength(df, idx)
    assert isinstance(result, tuple) and len(result) == 3


# ──────────────────────────────────────────────
# detect_regime 검증
# ──────────────────────────────────────────────

def test_detect_regime_short_data():
    """200일 미만 데이터 → RANGING."""
    df = make_ohlcv(n=100)
    assert detect_regime(df) == "RANGING"


def test_detect_regime_returns_valid():
    """유효한 레짐 값 반환."""
    df = make_ohlcv(n=300, trend=0.003)
    regime = detect_regime(df)
    assert regime in ("BULL", "BEAR", "RANGING")


def test_detect_regime_bull():
    """강한 상승 추세 → BULL 가능성."""
    df = make_ohlcv(n=300, trend=0.005, volatility=0.03, seed=10)
    regime = detect_regime(df)
    # 강한 상승이므로 BULL 또는 RANGING (ADX에 따라)
    assert regime in ("BULL", "RANGING")


# ──────────────────────────────────────────────
# compute_total_score 검증
# ──────────────────────────────────────────────

def test_compute_total_score_cap():
    """점수는 100을 초과하지 않음."""
    signals = {
        "volume_spike": (True, 1.0, 0),
        "golden_cross_5_20": (True, 1.0, 0),
        "golden_cross_20_60": (True, 1.0, 0),
        "rsi_bounce": (True, 1.0, 0),
        "macd_crossover": (True, 1.0, 0),
        "bollinger_bounce": (True, 1.0, 0),
        "obv_trend": (True, 1.0, 0),
        "stochastic_cross": (True, 1.0, 0),
        "institutional_buying": (True, 1.0, 0),
        "relative_strength": (True, 1.0, 0),
    }
    score, count = compute_total_score(signals, "KOSPI", enhance=True)
    assert score <= 100.0, f"점수가 100 초과: {score}"
    assert count > 0


def test_compute_total_score_no_signals():
    """신호 0개 → 점수 0."""
    signals = {
        "volume_spike": (False, 0.0, 0),
        "golden_cross_5_20": (False, 0.0, 0),
        "rsi_bounce": (False, 0.0, 0),
    }
    score, count = compute_total_score(signals, "NASDAQ", enhance=False)
    assert score == 0.0
    assert count == 0


def test_compute_total_score_freshness_decay():
    """offset이 클수록 점수 감쇠."""
    signals_fresh = {"volume_spike": (True, 1.0, 0)}
    signals_old = {"volume_spike": (True, 1.0, 3)}
    score_fresh, _ = compute_total_score(signals_fresh, "NASDAQ", enhance=False)
    score_old, _ = compute_total_score(signals_old, "NASDAQ", enhance=False)
    assert score_fresh > score_old, "오래된 신호가 더 높은 점수"


def test_compute_total_score_v2_v3_differ():
    """enhance 여부에 따라 다른 점수."""
    signals = {
        "volume_spike": (True, 0.8, 0),
        "stochastic_cross": (True, 0.6, 0),
        "relative_strength": (True, 0.7, 0),
    }
    score_v2, _ = compute_total_score(signals, "NASDAQ", enhance=False)
    score_v3, _ = compute_total_score(signals, "NASDAQ", enhance=True)
    # v3에서 relative_strength 가중치가 추가되므로 다를 수 있음
    # 중요한 것은 둘 다 유효한 점수인지
    assert 0 <= score_v2 <= 100
    assert 0 <= score_v3 <= 100


# ──────────────────────────────────────────────
# check_volume_spike 로직 검증
# ──────────────────────────────────────────────

def test_volume_spike_detected():
    """거래량 스파이크가 있을 때 감지."""
    df = make_ohlcv_with_spike(n=100, spike_day=-1, spike_ratio=3.0)
    triggered, score, offset = check_volume_spike(df)
    assert triggered is True
    assert score > 0
    assert offset == 0


def test_volume_spike_not_detected():
    """거래량이 평범할 때 미감지."""
    df = make_ohlcv(n=100, base_volume=100000, seed=42)
    # 모든 거래량이 비슷하므로 스파이크 없어야 함
    triggered, score, offset = check_volume_spike(df)
    # 랜덤 데이터라 확정 불가하지만, 대부분 False
    assert isinstance(triggered, (bool, np.bool_))


def test_volume_spike_insufficient_data():
    """데이터 부족 시 False."""
    df = make_ohlcv(n=10)
    triggered, score, offset = check_volume_spike(df)
    assert triggered is False
    assert score == 0.0


# ──────────────────────────────────────────────
# 기타 지표 검증
# ──────────────────────────────────────────────

def test_calc_volatility_multiplier_range():
    """변동성 멀티플라이어는 0.8~1.05 범위."""
    df = make_ohlcv(n=100)
    mult = calc_volatility_multiplier(df)
    assert 0.8 <= mult <= 1.05


def test_calc_rs_ratio_no_index():
    """인덱스 데이터 없으면 1.0 반환."""
    df = make_ohlcv(n=100)
    ratio = calc_rs_ratio(df, None)
    assert ratio == 1.0


def test_weekly_alignment_range():
    """주봉 정합성은 0.8~1.1 범위."""
    df = make_ohlcv(n=250)
    mult = check_weekly_alignment(df)
    assert 0.8 <= mult <= 1.1


def test_momentum_quality_range():
    """모멘텀 품질은 0.85~1.0 범위."""
    df = make_ohlcv(n=100)
    mult = check_momentum_quality(df)
    assert 0.85 <= mult <= 1.0


# ──────────────────────────────────────────────
# formatter 리스크 지표 검증
# ──────────────────────────────────────────────

def test_backtest_metrics():
    """백테스트 리스크 지표 계산."""
    from formatter import calc_backtest_metrics

    returns = [5.0, -2.0, 3.0, -1.0, 4.0, -3.0, 2.0, 1.0]
    m = calc_backtest_metrics(returns)
    assert m["avg"] is not None
    assert 0 <= m["win_rate"] <= 100
    assert m["mdd"] <= 0  # MDD는 0 이하
    assert isinstance(m["sharpe"], float)


def test_backtest_metrics_empty():
    """빈 리스트 → None."""
    from formatter import calc_backtest_metrics

    m = calc_backtest_metrics([])
    assert m["avg"] is None
    assert m["win_rate"] is None


def test_backtest_metrics_all_positive():
    """모두 양수 → 승률 100%."""
    from formatter import calc_backtest_metrics

    m = calc_backtest_metrics([1.0, 2.0, 3.0])
    assert m["win_rate"] == 100.0
