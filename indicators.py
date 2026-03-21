"""기술적 지표 계산 및 스코어링 모듈 v3.0 — 프로 애널리스트 기법 보강."""

import numpy as np
import ta
import pandas as pd

# 시장별 기본 가중치 (v2.0 호환 — enhance=False 시 사용)
WEIGHTS = {
    "KOSPI": {
        "volume_spike": 0.13,
        "institutional_buying": 0.15,
        "golden_cross_5_20": 0.10,
        "golden_cross_20_60": 0.10,
        "rsi_bounce": 0.12,
        "macd_crossover": 0.10,
        "bollinger_bounce": 0.10,
        "obv_trend": 0.08,
        "stochastic_cross": 0.12,
    },
    "NASDAQ": {
        "volume_spike": 0.15,
        "golden_cross_5_20": 0.13,
        "golden_cross_20_60": 0.13,
        "rsi_bounce": 0.14,
        "macd_crossover": 0.10,
        "bollinger_bounce": 0.12,
        "obv_trend": 0.10,
        "stochastic_cross": 0.13,
    },
}

# v3.0 기본 가중치 (relative_strength 포함)
WEIGHTS_V3 = {
    "KOSPI": {
        "volume_spike": 0.11,
        "institutional_buying": 0.15,
        "golden_cross_5_20": 0.09,
        "golden_cross_20_60": 0.09,
        "rsi_bounce": 0.08,
        "macd_crossover": 0.06,
        "bollinger_bounce": 0.09,
        "obv_trend": 0.08,
        "stochastic_cross": 0.13,
        "relative_strength": 0.12,
    },
    "NASDAQ": {
        "volume_spike": 0.13,
        "golden_cross_5_20": 0.10,
        "golden_cross_20_60": 0.10,
        "rsi_bounce": 0.09,
        "macd_crossover": 0.07,
        "bollinger_bounce": 0.10,
        "obv_trend": 0.09,
        "stochastic_cross": 0.16,
        "relative_strength": 0.16,
    },
}

# 레짐별 가중치 오버라이드 (BULL은 WEIGHTS_V3 기본값 사용)
REGIME_WEIGHT_OVERRIDES = {
    "BEAR": {
        "volume_spike": 0.20,
        "institutional_buying": 0.20,
        "golden_cross_5_20": 0.10,
        "golden_cross_20_60": 0.10,
        "rsi_bounce": 0.00,
        "macd_crossover": 0.00,
        "bollinger_bounce": 0.00,
        "obv_trend": 0.15,
        "stochastic_cross": 0.05,
        "relative_strength": 0.20,
    },
    "RANGING": {
        "volume_spike": 0.10,
        "institutional_buying": 0.15,
        "golden_cross_5_20": 0.06,
        "golden_cross_20_60": 0.06,
        "rsi_bounce": 0.18,
        "macd_crossover": 0.06,
        "bollinger_bounce": 0.16,
        "obv_trend": 0.07,
        "stochastic_cross": 0.16,
        "relative_strength": 0.00,
    },
}

# 신선도 감쇠 계수
FRESHNESS_DECAY = {0: 1.0, 1: 0.8, 2: 0.6, 3: 0.4}


# ──────────────────────────────────────────────
# 보강 1: 레짐 감지
# ──────────────────────────────────────────────

def detect_regime(df: pd.DataFrame) -> str:
    """ADX(14) + 200일 이평선으로 종목별 레짐(BULL/BEAR/RANGING) 판별."""
    if len(df) < 200:
        return "RANGING"
    try:
        adx_ind = ta.trend.ADXIndicator(df["High"], df["Low"], df["Close"], window=14)
        adx = adx_ind.adx()
        if adx.isna().iloc[-1]:
            return "RANGING"
        adx_val = adx.iloc[-1]
        ma200 = df["Close"].rolling(200).mean().iloc[-1]
        if pd.isna(ma200):
            return "RANGING"
        price = df["Close"].iloc[-1]
        if adx_val > 20:
            return "BULL" if price > ma200 else "BEAR"
        return "RANGING"
    except Exception:
        return "RANGING"


# ──────────────────────────────────────────────
# 보강 2: 상대강도 (Relative Strength)
# ──────────────────────────────────────────────

def check_relative_strength(df: pd.DataFrame, index_df: pd.DataFrame | None) -> tuple[bool, float, int]:
    """종목의 60일 수익률을 지수 대비로 비교. RS > 1.0이면 아웃퍼포머."""
    if index_df is None or len(df) < 60 or len(index_df) < 60:
        return False, 0.0, 0
    try:
        stock_close = df["Close"]
        # index_df의 Close 컬럼명이 다를 수 있음 (pykrx: 종가)
        if "Close" in index_df.columns:
            idx_close = index_df["Close"]
        elif "종가" in index_df.columns:
            idx_close = index_df["종가"]
        else:
            return False, 0.0, 0

        stock_ret = (stock_close.iloc[-1] / stock_close.iloc[-60]) - 1.0
        idx_ret = (idx_close.iloc[-1] / idx_close.iloc[-60]) - 1.0
        rs = (1 + stock_ret) / (1 + idx_ret)

        if rs > 1.0:
            score = min((rs - 1.0) / 0.5, 1.0)
            return True, score, 0
        return False, 0.0, 0
    except Exception:
        return False, 0.0, 0


def calc_rs_ratio(df: pd.DataFrame, index_df: pd.DataFrame | None) -> float:
    """RS 비율 계산 (페널티 판단용). RS < 0.8이면 페널티 대상."""
    if index_df is None or len(df) < 60 or len(index_df) < 60:
        return 1.0
    try:
        stock_close = df["Close"]
        if "Close" in index_df.columns:
            idx_close = index_df["Close"]
        elif "종가" in index_df.columns:
            idx_close = index_df["종가"]
        else:
            return 1.0
        stock_ret = (stock_close.iloc[-1] / stock_close.iloc[-60]) - 1.0
        idx_ret = (idx_close.iloc[-1] / idx_close.iloc[-60]) - 1.0
        return (1 + stock_ret) / (1 + idx_ret)
    except Exception:
        return 1.0


# ──────────────────────────────────────────────
# 보강 3: 변동성 조정
# ──────────────────────────────────────────────

def calc_volatility_multiplier(df: pd.DataFrame) -> float:
    """20일 수익률의 연환산 변동성 기반 페널티/보너스."""
    if len(df) < 21:
        return 1.0
    try:
        returns = df["Close"].pct_change().dropna().iloc[-20:]
        if len(returns) < 10:
            return 1.0
        vol_annual = returns.std() * np.sqrt(252) * 100  # 연환산 %
        if vol_annual > 40:
            return 0.80
        elif vol_annual < 20:
            return 1.05
        return 1.00
    except Exception:
        return 1.0


# ──────────────────────────────────────────────
# 보강 4: 멀티타임프레임 확인
# ──────────────────────────────────────────────

def check_weekly_alignment(df: pd.DataFrame) -> float:
    """일봉 vs 주봉 추세 정합성 확인. 일치시 보너스, 반대시 감점."""
    if len(df) < 60:
        return 1.0
    try:
        # 일봉 추세: 5MA vs 20MA
        ma5 = df["Close"].rolling(5).mean().iloc[-1]
        ma20 = df["Close"].rolling(20).mean().iloc[-1]
        daily_bullish = ma5 > ma20

        # 주봉으로 리샘플
        df_w = df.resample("W").agg({
            "Open": "first", "High": "max", "Low": "min",
            "Close": "last", "Volume": "sum",
        }).dropna()

        if len(df_w) < 20:
            return 1.0

        w_ma20 = df_w["Close"].rolling(20).mean().iloc[-1]
        if pd.isna(w_ma20):
            return 1.0
        weekly_bullish = df_w["Close"].iloc[-1] > w_ma20

        if daily_bullish and weekly_bullish:
            return 1.10
        elif daily_bullish and not weekly_bullish:
            return 0.80
        return 1.00
    except Exception:
        return 1.0


# ──────────────────────────────────────────────
# 보강 5: 모멘텀 품질 체크
# ──────────────────────────────────────────────

def check_momentum_quality(df: pd.DataFrame) -> float:
    """거래량 뒷받침 + RSI 다이버전스 체크. 최소 0.85, 최대 1.00."""
    if len(df) < 30:
        return 1.0
    try:
        mult = 1.0
        close = df["Close"]
        vol = df["Volume"]
        returns = close.pct_change()

        # 상승일 평균 거래량 < 전체 평균 80% → 페널티
        recent = df.iloc[-20:]
        up_days = recent[recent["Close"].pct_change() > 0]
        if len(up_days) > 0:
            avg_up_vol = up_days["Volume"].mean()
            avg_total_vol = recent["Volume"].mean()
            if avg_total_vol > 0 and avg_up_vol < avg_total_vol * 0.8:
                mult *= 0.95

        # RSI 다이버전스: 20일 신고가인데 RSI가 이전 신고가 대비 하락
        rsi = ta.momentum.RSIIndicator(close, window=14).rsi()
        if not rsi.isna().iloc[-1]:
            # 최근 20일 내 신고가 확인
            high_20 = close.iloc[-20:].max()
            if close.iloc[-1] >= high_20 * 0.99:  # 거의 신고가
                # 이전 신고가 시점 찾기 (20~60일 전)
                if len(close) >= 60:
                    prev_period = close.iloc[-60:-20]
                    if len(prev_period) > 0:
                        prev_high_idx = prev_period.idxmax()
                        prev_high_rsi = rsi.loc[prev_high_idx] if prev_high_idx in rsi.index else None
                        current_rsi = rsi.iloc[-1]
                        if prev_high_rsi is not None and not pd.isna(prev_high_rsi):
                            if current_rsi < prev_high_rsi - 5:  # RSI 5포인트 이상 하락
                                mult *= 0.90

        return max(mult, 0.85)
    except Exception:
        return 1.0


# ──────────────────────────────────────────────
# 기존 지표 함수
# ──────────────────────────────────────────────

def check_volume_spike(df: pd.DataFrame) -> tuple[bool, float, int]:
    """거래량 급증: 최근 거래량이 20일 평균의 2배 이상."""
    if len(df) < 21:
        return False, 0.0, 0
    vol = df["Volume"]
    avg_20 = vol.iloc[-21:-1].mean()
    if avg_20 == 0:
        return False, 0.0, 0
    # 최근 3일 순회하여 가장 최근 발생일 찾기
    for offset in range(3):
        idx = -1 - offset
        if abs(idx) > len(vol):
            continue
        ratio = vol.iloc[idx] / avg_20
        if ratio >= 2.0:
            score = min(ratio / 5.0, 1.0)
            return True, score, offset
    return False, 0.0, 0


def check_golden_cross(df: pd.DataFrame, short: int, long: int) -> tuple[bool, float, int]:
    """골든크로스: 단기 이평선이 장기 이평선을 최근 3일 이내 상향 돌파."""
    if len(df) < long + 3:
        return False, 0.0, 0
    ma_short = df["Close"].rolling(short).mean()
    ma_long = df["Close"].rolling(long).mean()
    for offset in range(3):
        i = -1 - offset
        prev = i - 1
        if (
            ma_short.iloc[prev] <= ma_long.iloc[prev]
            and ma_short.iloc[i] > ma_long.iloc[i]
        ):
            gap = (ma_short.iloc[i] - ma_long.iloc[i]) / ma_long.iloc[i]
            return True, min(gap * 50, 1.0), offset
    return False, 0.0, 0


def check_rsi_bounce(df: pd.DataFrame, enhance: bool = False) -> tuple[bool, float, int]:
    """RSI 반등: 최근 5일 이내 RSI가 30 이하였다가 현재 30 이상으로 반등.

    enhance=True: 20MA < 60MA (하락추세)이면 신호 차단 (낙하하는 칼날 방지).
    """
    if len(df) < 20:
        return False, 0.0, 0
    # 보강 6: 하락추세 필터
    if enhance and len(df) >= 60:
        ma20 = df["Close"].rolling(20).mean().iloc[-1]
        ma60 = df["Close"].rolling(60).mean().iloc[-1]
        if not pd.isna(ma20) and not pd.isna(ma60) and ma20 < ma60:
            return False, 0.0, 0

    rsi = ta.momentum.RSIIndicator(df["Close"], window=14).rsi()
    rsi_vals = rsi.iloc[-5:]
    if rsi_vals.isna().all():
        return False, 0.0, 0
    # 현재부터 과거로 탐색하여 반등 시점 찾기
    for offset in range(3):
        curr_idx = -1 - offset
        if abs(curr_idx) >= len(rsi_vals):
            continue
        current_rsi = rsi.iloc[curr_idx]
        if pd.isna(current_rsi) or current_rsi <= 30:
            continue
        # curr_idx 이전에 과매도 구간이 있었는지 확인
        lookback = rsi.iloc[max(curr_idx - 4, -len(rsi)):curr_idx]
        if lookback.empty:
            continue
        was_oversold = (lookback <= 30).any()
        if was_oversold:
            score = min((current_rsi - 30) / 20, 1.0)
            return True, score, offset
    return False, 0.0, 0


def check_macd_crossover(df: pd.DataFrame) -> tuple[bool, float, int]:
    """MACD 크로스오버: 히스토그램이 음에서 양으로 전환."""
    if len(df) < 35:
        return False, 0.0, 0
    macd_ind = ta.trend.MACD(df["Close"])
    hist = macd_ind.macd_diff()
    if len(hist) < 3 or hist.isna().iloc[-2] or hist.isna().iloc[-1]:
        return False, 0.0, 0
    for offset in range(3):
        i = -1 - offset
        prev = i - 1
        if abs(prev) > len(hist):
            continue
        if hist.iloc[prev] < 0 and hist.iloc[i] >= 0:
            score = min(abs(hist.iloc[i]) / (df["Close"].iloc[-1] * 0.01), 1.0)
            return True, score, offset
    return False, 0.0, 0


def check_institutional_buying(df: pd.DataFrame) -> tuple[bool, float, int]:
    """기관/외국인 순매수 (KOSPI 전용)."""
    if "Institution" not in df.columns or "Foreign" not in df.columns:
        return False, 0.0, 0
    if len(df) < 5:
        return False, 0.0, 0
    inst_5 = df["Institution"].iloc[-5:].sum()
    frgn_5 = df["Foreign"].iloc[-5:].sum()
    both = inst_5 > 0 and frgn_5 > 0
    either = inst_5 > 0 or frgn_5 > 0
    if not either:
        return False, 0.0, 0
    vol_5 = df["Volume"].iloc[-5:].sum()
    ratio = (abs(inst_5) + abs(frgn_5)) / (vol_5 + 1)
    if both:
        score = min(0.7 + ratio * 3, 1.0)
    else:
        score = min(0.3 + ratio * 3, 0.6)
    # 기관매수는 5일 누적이므로 offset 0 고정
    return True, score, 0


def check_bollinger_bounce(df: pd.DataFrame, enhance: bool = False) -> tuple[bool, float, int]:
    """볼린저 밴드 반등: 하단밴드 이하 → 복귀.

    enhance=True: 하락추세 필터 + 지지 테스트 2회 미만이면 점수 ×0.5.
    """
    if len(df) < 25:
        return False, 0.0, 0
    # 보강 6: 하락추세 필터
    if enhance and len(df) >= 60:
        ma20 = df["Close"].rolling(20).mean().iloc[-1]
        ma60 = df["Close"].rolling(60).mean().iloc[-1]
        if not pd.isna(ma20) and not pd.isna(ma60) and ma20 < ma60:
            return False, 0.0, 0

    bb = ta.volatility.BollingerBands(df["Close"], window=20, window_dev=2)
    lower = bb.bollinger_lband()
    upper = bb.bollinger_hband()
    mid = bb.bollinger_mavg()
    close = df["Close"]

    # 최근 5일 이내 하단밴드 이하 터치 확인
    for offset in range(3):
        curr_idx = -1 - offset
        if abs(curr_idx) >= len(close):
            continue
        # 현재는 하단밴드 위에 있어야 함
        if close.iloc[curr_idx] <= lower.iloc[curr_idx]:
            continue
        # curr_idx 이전 5일 이내에 하단밴드 이하가 있었는지
        lookback_start = max(curr_idx - 5, -len(close))
        was_below = False
        for j in range(lookback_start, curr_idx):
            if close.iloc[j] <= lower.iloc[j]:
                was_below = True
                break
        if was_below:
            band_width = upper.iloc[curr_idx] - lower.iloc[curr_idx]
            if band_width > 0:
                bounce_dist = close.iloc[curr_idx] - lower.iloc[curr_idx]
                score = min(bounce_dist / band_width, 1.0)
            else:
                score = 0.5

            # 보강 6: 지지 테스트 횟수 확인
            if enhance:
                support_tests = 0
                test_range = close.iloc[max(-len(close), curr_idx - 20):curr_idx]
                lower_range = lower.iloc[max(-len(lower), curr_idx - 20):curr_idx]
                for k in range(len(test_range)):
                    if test_range.iloc[k] <= lower_range.iloc[k] * 1.01:
                        support_tests += 1
                if support_tests < 2:
                    score *= 0.5

            return True, score, offset
    return False, 0.0, 0


def check_obv_trend(df: pd.DataFrame) -> tuple[bool, float, int]:
    """OBV 상승 추세: 최근 10일 OBV 선형회귀 기울기 양수."""
    if len(df) < 15:
        return False, 0.0, 0
    obv = ta.volume.OnBalanceVolumeIndicator(df["Close"], df["Volume"]).on_balance_volume()
    obv_10 = obv.iloc[-10:]
    if obv_10.isna().any() or len(obv_10) < 10:
        return False, 0.0, 0
    x = np.arange(10, dtype=float)
    y = obv_10.values.astype(float)
    # 선형회귀 기울기
    slope = np.polyfit(x, y, 1)[0]
    if slope <= 0:
        return False, 0.0, 0
    # 기울기를 OBV 평균 대비 상대 크기로 정규화
    obv_mean = abs(y.mean()) + 1
    relative_slope = slope / obv_mean * 10
    score = min(relative_slope, 1.0)
    return True, max(score, 0.1), 0  # OBV는 추세이므로 offset 0


def check_stochastic_cross(df: pd.DataFrame) -> tuple[bool, float, int]:
    """스토캐스틱 골든크로스: %K가 %D를 과매도 구간에서 상향돌파."""
    if len(df) < 20:
        return False, 0.0, 0
    stoch = ta.momentum.StochasticOscillator(
        df["High"], df["Low"], df["Close"], window=14, smooth_window=3
    )
    k = stoch.stoch()
    d = stoch.stoch_signal()
    if k.isna().iloc[-1] or d.isna().iloc[-1]:
        return False, 0.0, 0
    for offset in range(3):
        i = -1 - offset
        prev = i - 1
        if abs(prev) > len(k) or pd.isna(k.iloc[prev]) or pd.isna(d.iloc[prev]):
            continue
        # %K가 %D를 상향돌파
        if k.iloc[prev] <= d.iloc[prev] and k.iloc[i] > d.iloc[i]:
            # 돌파 시점 %K가 20 이하 (과매도)
            cross_k = k.iloc[prev]
            if cross_k <= 20:
                score = (20 - cross_k) / 20
                return True, max(score, 0.1), offset
    return False, 0.0, 0


# ──────────────────────────────────────────────
# 스코어링
# ──────────────────────────────────────────────

def apply_freshness(signals: dict[str, tuple[bool, float, int]]) -> dict[str, tuple[bool, float, int]]:
    """신호 신선도 가중 적용. offset에 따라 점수 감쇠."""
    adjusted = {}
    for key, (triggered, score, offset) in signals.items():
        if triggered:
            decay = FRESHNESS_DECAY.get(offset, 0.3)
            adjusted[key] = (True, score * decay, offset)
        else:
            adjusted[key] = (False, 0.0, offset)
    return adjusted


def apply_combo_bonus(signals: dict[str, tuple[bool, float, int]]) -> float:
    """복합 신호 보너스 계산."""
    bonus = 0.0
    active = {k for k, (triggered, _, _) in signals.items() if triggered}

    # 거래량 급증 + MACD 크로스
    if "volume_spike" in active and "macd_crossover" in active:
        bonus += 5.0
    # RSI 반등 + 스토캐스틱 크로스
    if "rsi_bounce" in active and "stochastic_cross" in active:
        bonus += 5.0
    # 볼린저 반등 + RSI 반등
    if "bollinger_bounce" in active and "rsi_bounce" in active:
        bonus += 3.0
    # 모멘텀 신호 3개 이상 동시
    momentum_signals = {"rsi_bounce", "macd_crossover", "stochastic_cross", "bollinger_bounce"}
    if len(active & momentum_signals) >= 3:
        bonus += 5.0

    return bonus


def compute_total_score(
    signals: dict[str, tuple[bool, float, int]],
    market: str,
    regime: str = "BULL",
    vol_mult: float = 1.0,
    enhance: bool = False,
) -> tuple[float, int]:
    """freshness 적용 → 가중합산 → 변동성 조정 → combo 보너스 → 최종 점수 (0~100 캡).

    enhance=True: v3.0 레짐 기반 가중치 + 변동성 멀티플라이어 적용.
    enhance=False: v2.0 호환 모드.
    """
    # 가중치 선택
    if enhance:
        if regime in REGIME_WEIGHT_OVERRIDES:
            weights = REGIME_WEIGHT_OVERRIDES[regime]
        else:
            weights = WEIGHTS_V3[market]
    else:
        weights = WEIGHTS[market]

    # 1) 신선도 적용
    fresh_signals = apply_freshness(signals)

    # 2) 가중 합산
    total = 0.0
    count = 0
    for key, (triggered, score, _offset) in fresh_signals.items():
        if key not in weights:
            continue
        if triggered:
            total += weights[key] * score
            count += 1

    weighted_score = total * 100

    # 3) 변동성 조정 (콤보보너스 전에 적용)
    if enhance:
        weighted_score *= vol_mult

    # 4) 콤보 보너스
    bonus = apply_combo_bonus(signals)
    final = min(weighted_score + bonus, 100.0)

    return round(final, 1), count
