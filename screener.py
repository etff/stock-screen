"""퀀트 주식 스크리너 v3.0 - 프로 애널리스트 기법 보강."""

import argparse
import os
import pickle
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from indicators import (
    check_bollinger_bounce,
    check_golden_cross,
    check_institutional_buying,
    check_macd_crossover,
    check_obv_trend,
    check_relative_strength,
    check_rsi_bounce,
    check_stochastic_cross,
    check_volume_spike,
    calc_rs_ratio,
    calc_volatility_multiplier,
    check_momentum_quality,
    check_weekly_alignment,
    compute_total_score,
    detect_regime,
)

# ──────────────────────────────────────────────
# 캐싱
# ──────────────────────────────────────────────

CACHE_DIR = Path(__file__).parent / ".cache"


def _cache_path(ticker: str, date_str: str, days: int) -> Path:
    return CACHE_DIR / f"{ticker}_{date_str}_{days}d.pkl"


def _save_cache(ticker: str, days: int, df: pd.DataFrame):
    """OHLCV DataFrame을 캐시에 저장."""
    CACHE_DIR.mkdir(exist_ok=True)
    date_str = datetime.today().strftime("%Y%m%d")
    path = _cache_path(ticker, date_str, days)
    with open(path, "wb") as f:
        pickle.dump(df, f)


def _load_cache(ticker: str, days: int) -> pd.DataFrame | None:
    """오늘 날짜 캐시에서 요청 days 이상의 데이터를 로드."""
    date_str = datetime.today().strftime("%Y%m%d")
    # 정확히 일치하는 캐시 먼저 확인
    path = _cache_path(ticker, date_str, days)
    if path.exists():
        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        except Exception:
            pass
    # 더 긴 데이터의 캐시가 있으면 재사용
    import glob as _glob
    pattern = str(CACHE_DIR / f"{ticker}_{date_str}_*d.pkl")
    for cached_file in sorted(_glob.glob(pattern)):
        try:
            cached_days = int(Path(cached_file).stem.split("_")[-1].rstrip("d"))
            if cached_days >= days:
                with open(cached_file, "rb") as f:
                    return pickle.load(f)
        except (ValueError, Exception):
            continue
    return None


def _cleanup_old_cache():
    """3일 이상 된 캐시 파일 자동 삭제."""
    if not CACHE_DIR.exists():
        return
    cutoff = time.time() - 3 * 86400
    for f in CACHE_DIR.iterdir():
        try:
            if f.suffix == ".pkl" and f.stat().st_mtime < cutoff:
                f.unlink(missing_ok=True)
        except (FileNotFoundError, OSError):
            pass


# ──────────────────────────────────────────────
# 지수 OHLCV 데이터 (상대강도용)
# ──────────────────────────────────────────────

_INDEX_CACHE: dict[str, pd.DataFrame] = {}


def _fetch_kospi_index_ohlcv(days: int = 300) -> pd.DataFrame | None:
    """pykrx로 KOSPI 지수 OHLCV. 세션 내 1회 호출 후 캐시."""
    cache_key = f"KOSPI_INDEX_{days}"
    if cache_key in _INDEX_CACHE:
        return _INDEX_CACHE[cache_key]
    try:
        from pykrx import stock
        end = datetime.today()
        start = end - timedelta(days=days)
        fmt = "%Y%m%d"
        df = stock.get_index_ohlcv(start.strftime(fmt), end.strftime(fmt), "1001")
        if df.empty:
            return None
        _INDEX_CACHE[cache_key] = df
        return df
    except Exception:
        return None


def _fetch_nasdaq_index_ohlcv(days: int = 300) -> pd.DataFrame | None:
    """yfinance로 ^IXIC (NASDAQ Composite) OHLCV. 세션 내 1회 호출 후 캐시."""
    cache_key = f"NASDAQ_INDEX_{days}"
    if cache_key in _INDEX_CACHE:
        return _INDEX_CACHE[cache_key]
    try:
        import yfinance as yf
        idx = yf.Ticker("^IXIC")
        df = idx.history(period=f"{days}d")
        if df.empty:
            return None
        _INDEX_CACHE[cache_key] = df
        return df
    except Exception:
        return None


# ──────────────────────────────────────────────
# KOSPI 데이터 수집
# ──────────────────────────────────────────────

KOSPI_100 = [
    ("005930", "삼성전자"), ("000660", "SK하이닉스"), ("005380", "현대차"),
    ("373220", "LG에너지솔루션"), ("402340", "SK스퀘어"), ("207940", "삼성바이오로직스"),
    ("000270", "기아"), ("034020", "두산에너빌리티"), ("329180", "HD현대중공업"),
    ("012450", "한화에어로스페이스"), ("028260", "삼성물산"), ("105560", "KB금융"),
    ("068270", "셀트리온"), ("012330", "현대모비스"), ("032830", "삼성생명"),
    ("055550", "신한지주"), ("042660", "한화오션"), ("010130", "고려아연"),
    ("006800", "미래에셋증권"), ("035420", "NAVER"), ("267260", "HD현대일렉트릭"),
    ("015760", "한국전력"), ("006400", "삼성SDI"), ("086790", "하나금융지주"),
    ("009150", "삼성전기"), ("005490", "POSCO홀딩스"), ("009540", "HD한국조선해양"),
    ("042700", "한미반도체"), ("051910", "LG화학"), ("034730", "SK"),
    ("035720", "카카오"), ("316140", "우리금융지주"), ("298040", "효성중공업"),
    ("010140", "삼성중공업"), ("064350", "현대로템"), ("000810", "삼성화재"),
    ("066570", "LG전자"), ("010120", "LS ELECTRIC"), ("267250", "HD현대"),
    ("138040", "메리츠금융지주"), ("003670", "포스코퓨처엠"), ("086280", "현대글로비스"),
    ("096770", "SK이노베이션"), ("272210", "한화시스템"), ("000150", "두산"),
    ("024110", "기업은행"), ("011200", "HMM"), ("033780", "KT&G"),
    ("047810", "한국항공우주"), ("000720", "현대건설"), ("017670", "SK텔레콤"),
    ("352820", "하이브"), ("003550", "LG"), ("030200", "KT"),
    ("018260", "삼성에스디에스"), ("071050", "한국금융지주"), ("307950", "현대오토에버"),
    ("323410", "카카오뱅크"), ("005830", "DB손해보험"), ("047050", "포스코인터내셔널"),
    ("005940", "NH투자증권"), ("039490", "키움증권"), ("010950", "S-Oil"),
    ("259960", "크래프톤"), ("278470", "에이피알"), ("079550", "LIG넥스원"),
    ("180640", "한진칼"), ("003490", "대한항공"), ("000880", "한화"),
    ("016360", "삼성증권"), ("326030", "SK바이오팜"), ("007660", "이수페타시스"),
    ("003230", "삼양식품"), ("009830", "한화솔루션"), ("377300", "카카오페이"),
    ("161390", "한국타이어앤테크놀로지"), ("006260", "LS"), ("090430", "아모레퍼시픽"),
    ("000100", "유한양행"), ("443060", "HD현대마린솔루션"), ("128940", "한미약품"),
    ("011070", "LG이노텍"), ("029780", "삼성카드"), ("064400", "LG씨엔에스"),
    ("034220", "LG디스플레이"), ("028050", "삼성E&A"), ("032640", "LG유플러스"),
    ("454910", "두산로보틱스"), ("267270", "HD건설기계"), ("001440", "대한전선"),
    ("052690", "한전기술"), ("078930", "GS"), ("001040", "CJ"),
    ("241560", "두산밥캣"), ("004020", "현대제철"), ("138930", "BNK금융지주"),
    ("175330", "JB금융지주"), ("022100", "포스코DX"), ("021240", "코웨이"),
    ("002380", "KCC"),
]


def fetch_kospi_stocks():
    """KOSPI 주요 종목 리스트 반환."""
    return list(KOSPI_100)


def _fetch_naver_investor(ticker: str) -> dict[str, list]:
    """네이버 금융에서 기관/외국인 순매매량 스크래핑."""
    import requests
    from bs4 import BeautifulSoup
    import re

    result = {"dates": [], "institution": [], "foreign": []}
    try:
        url = f"https://finance.naver.com/item/frgn.naver?code={ticker}&page=1"
        headers = {"User-Agent": "Mozilla/5.0"}
        resp = requests.get(url, headers=headers, timeout=5)
        soup = BeautifulSoup(resp.text, "html.parser")

        tables = soup.select("table.type2")
        if len(tables) < 2:
            return result

        for row in tables[1].select("tr"):
            tds = row.select("td")
            if len(tds) < 7:
                continue
            date_text = tds[0].text.strip()
            if not re.match(r"\d{4}\.\d{2}\.\d{2}", date_text):
                continue
            inst_text = tds[5].text.strip().replace(",", "").replace("+", "")
            frgn_text = tds[6].text.strip().replace(",", "").replace("+", "")
            try:
                result["dates"].append(date_text.replace(".", "-"))
                result["institution"].append(int(inst_text))
                result["foreign"].append(int(frgn_text))
            except ValueError:
                pass
    except Exception:
        pass
    return result


def fetch_kospi_ohlcv(ticker: str, days: int = 120, use_cache: bool = True) -> pd.DataFrame | None:
    """pykrx로 KOSPI 종목 OHLCV + 네이버 금융에서 투자자별 순매수 수집."""
    if use_cache:
        cached = _load_cache(ticker, days)
        if cached is not None:
            return cached

    from pykrx import stock

    end = datetime.today()
    start = end - timedelta(days=days)
    fmt = "%Y%m%d"

    try:
        df = stock.get_market_ohlcv(start.strftime(fmt), end.strftime(fmt), ticker)
        if df.empty or len(df) < 20:
            return None

        col_map = {"시가": "Open", "고가": "High", "저가": "Low", "종가": "Close", "거래량": "Volume"}
        df = df.rename(columns=col_map)

        inv = _fetch_naver_investor(ticker)
        if inv["dates"]:
            inv_df = pd.DataFrame({
                "Institution": inv["institution"],
                "Foreign": inv["foreign"],
            }, index=pd.to_datetime(inv["dates"]))
            df["Institution"] = inv_df["Institution"].reindex(df.index).fillna(0)
            df["Foreign"] = inv_df["Foreign"].reindex(df.index).fillna(0)

        if use_cache:
            _save_cache(ticker, days, df)
        return df
    except Exception:
        return None


# ──────────────────────────────────────────────
# NASDAQ 데이터 수집
# ──────────────────────────────────────────────

NASDAQ_100 = [
    "AAPL", "ABNB", "ADBE", "ADI", "ADP", "ADSK", "AEP", "ALNY", "AMAT", "AMD",
    "AMGN", "AMZN", "APP", "ARM", "ASML", "AVGO", "AXON", "BKNG", "BKR", "CCEP",
    "CDNS", "CEG", "CHTR", "CMCSA", "COST", "CPRT", "CRWD", "CSCO", "CSGP", "CSX",
    "CTAS", "CTSH", "DASH", "DDOG", "DXCM", "EA", "EXC", "FANG", "FAST", "FER",
    "FTNT", "GEHC", "GILD", "GOOG", "GOOGL", "HON", "IDXX", "INSM", "INTC", "INTU",
    "ISRG", "KDP", "KHC", "KLAC", "LIN", "LRCX", "MAR", "MCHP", "MDLZ", "MELI",
    "META", "MNST", "MPWR", "MRVL", "MSFT", "MSTR", "MU", "NFLX", "NVDA", "NXPI",
    "ODFL", "ORLY", "PANW", "PAYX", "PCAR", "PDD", "PEP", "PLTR", "PYPL", "QCOM",
    "REGN", "ROP", "ROST", "SBUX", "SHOP", "SNPS", "STX", "TEAM", "TMUS", "TRI",
    "TSLA", "TTWO", "TXN", "VRSK", "VRTX", "WBD", "WDAY", "WDC", "WMT", "XEL", "ZS",
]


def fetch_nasdaq_ohlcv(ticker: str, days: int = 120, use_cache: bool = True) -> pd.DataFrame | None:
    """yfinance로 NASDAQ 종목 OHLCV 데이터 수집."""
    if use_cache:
        cached = _load_cache(ticker, days)
        if cached is not None:
            return cached

    import yfinance as yf

    try:
        stock = yf.Ticker(ticker)
        df = stock.history(period=f"{days}d")
        if df.empty or len(df) < 20:
            return None
        if use_cache:
            _save_cache(ticker, days, df)
        return df
    except Exception:
        return None


# ──────────────────────────────────────────────
# 시장 컨텍스트
# ──────────────────────────────────────────────

# 시장 보정 계수 테이블: (추세, VIX 구간) → 계수
MARKET_ADJUSTMENT = {
    ("상승", "low"):    1.00,
    ("상승", "mid"):    0.95,
    ("상승", "high"):   0.85,
    ("하락", "low"):    0.90,
    ("하락", "mid"):    0.80,
    ("하락", "high"):   0.70,
}


def _get_vix() -> float | None:
    """VIX 현재 값 조회."""
    import yfinance as yf
    try:
        vix = yf.Ticker("^VIX")
        hist = vix.history(period="5d")
        if hist.empty:
            return None
        return hist["Close"].iloc[-1]
    except Exception:
        return None


def _get_index_trend_yf(symbol: str) -> str | None:
    """yfinance로 지수 추세 판단 (20MA vs 60MA)."""
    import yfinance as yf
    try:
        idx = yf.Ticker(symbol)
        hist = idx.history(period="120d")
        if len(hist) < 60:
            return None
        ma20 = hist["Close"].rolling(20).mean().iloc[-1]
        ma60 = hist["Close"].rolling(60).mean().iloc[-1]
        return "상승" if ma20 > ma60 else "하락"
    except Exception:
        return None


def _get_kospi_trend() -> str | None:
    """KOSPI 지수 추세 판단."""
    try:
        from pykrx import stock
        end = datetime.today()
        start = end - timedelta(days=120)
        fmt = "%Y%m%d"
        df = stock.get_index_ohlcv(start.strftime(fmt), end.strftime(fmt), "1001")
        if df.empty or len(df) < 60:
            return None
        close = df["종가"] if "종가" in df.columns else df.iloc[:, 3]
        ma20 = close.rolling(20).mean().iloc[-1]
        ma60 = close.rolling(60).mean().iloc[-1]
        return "상승" if ma20 > ma60 else "하락"
    except Exception:
        return None


def _vix_category(vix: float) -> str:
    if vix < 20:
        return "low"
    elif vix <= 30:
        return "mid"
    else:
        return "high"


def get_market_context(market: str) -> dict:
    """시장 컨텍스트 수집 → 보정 계수 산출."""
    ctx = {"trend": None, "vix": None, "vix_cat": None, "adjustment": 1.0}

    # VIX
    vix = _get_vix()
    if vix is not None:
        ctx["vix"] = round(vix, 2)
        ctx["vix_cat"] = _vix_category(vix)

    # 지수 추세
    if market == "KOSPI":
        ctx["trend"] = _get_kospi_trend()
    else:
        ctx["trend"] = _get_index_trend_yf("^IXIC")

    # 보정 계수
    if ctx["trend"] and ctx["vix_cat"]:
        ctx["adjustment"] = MARKET_ADJUSTMENT.get(
            (ctx["trend"], ctx["vix_cat"]), 1.0
        )

    return ctx


# ──────────────────────────────────────────────
# 종목 필터링
# ──────────────────────────────────────────────

def _filter_stock(df: pd.DataFrame) -> tuple[bool, str]:
    """종목 필터링. (통과 여부, 사유) 반환."""
    # 데이터 60일 미만 제외
    if len(df) < 60:
        return False, "데이터 부족 (60일 미만)"
    # 당일 등락률 +15% 이상 제외
    if len(df) >= 2:
        prev_close = df["Close"].iloc[-2]
        if prev_close > 0:
            change_pct = (df["Close"].iloc[-1] - prev_close) / prev_close * 100
            if change_pct >= 15:
                return False, f"급등 종목 제외 (+{change_pct:.1f}%)"
    return True, ""


# ──────────────────────────────────────────────
# 스크리닝 로직
# ──────────────────────────────────────────────

def screen_stock(
    df: pd.DataFrame,
    market: str,
    enhance: bool = True,
    index_df: pd.DataFrame | None = None,
) -> dict | None:
    """종목 하나에 대해 지표 평가 후 스코어 반환.

    enhance=True: v3.0 (레짐 감지, 상대강도, 변동성, 멀티타임프레임, 모멘텀 품질)
    enhance=False: v2.0 호환 모드
    """
    signals = {}
    signals["volume_spike"] = check_volume_spike(df)
    signals["golden_cross_5_20"] = check_golden_cross(df, 5, 20)
    signals["golden_cross_20_60"] = check_golden_cross(df, 20, 60)
    signals["rsi_bounce"] = check_rsi_bounce(df, enhance=enhance)
    signals["macd_crossover"] = check_macd_crossover(df)
    signals["bollinger_bounce"] = check_bollinger_bounce(df, enhance=enhance)
    signals["obv_trend"] = check_obv_trend(df)
    signals["stochastic_cross"] = check_stochastic_cross(df)

    if market == "KOSPI":
        signals["institutional_buying"] = check_institutional_buying(df)

    # v3.0 보강 지표
    regime = "BULL"
    vol_mult = 1.0
    weekly_align = 1.0
    momentum_qual = 1.0
    rs_penalty = 1.0
    rs_ratio = 1.0

    if enhance:
        # 1. 레짐 감지
        regime = detect_regime(df)
        # 2. 상대강도
        signals["relative_strength"] = check_relative_strength(df, index_df)
        rs_ratio = calc_rs_ratio(df, index_df)
        # 3. 변동성 멀티플라이어
        vol_mult = calc_volatility_multiplier(df)

    # 점수 계산
    score, sig_count = compute_total_score(
        signals, market, regime=regime, vol_mult=vol_mult, enhance=enhance
    )

    total_indicators = 10 if (enhance and market == "KOSPI") else (
        9 if (enhance or market == "KOSPI") else 8
    )

    if enhance:
        # 4. RS < 0.8 페널티
        if rs_ratio < 0.8:
            rs_penalty = 0.7
            score = round(score * rs_penalty, 1)
        # 5. 멀티타임프레임 확인
        weekly_align = check_weekly_alignment(df)
        score = round(min(score * weekly_align, 100.0), 1)
        # 6. 모멘텀 품질 체크
        momentum_qual = check_momentum_quality(df)
        score = round(min(score * momentum_qual, 100.0), 1)

    result = {
        "score": score,
        "signal_count": sig_count,
        "total_indicators": total_indicators,
        "close": df["Close"].iloc[-1],
        "signals": signals,
    }

    # v3.0 보강 메타 데이터
    if enhance:
        result["regime"] = regime
        result["volatility_mult"] = round(vol_mult, 2)
        result["weekly_alignment"] = round(weekly_align, 2)
        result["momentum_quality"] = round(momentum_qual, 2)
        result["rs_penalty"] = round(rs_penalty, 2)

    return result


def run_kospi(
    top: int,
    min_signals: int,
    use_cache: bool = True,
    market_adj: float = 1.0,
    enhance: bool = True,
) -> list[dict]:
    """KOSPI 전 종목 스크리닝."""
    print("\n[KOSPI] 종목 리스트 로딩 중...")
    stocks = fetch_kospi_stocks()
    print(f"[KOSPI] {len(stocks)}개 종목 스크리닝 시작\n")

    # 지수 데이터 (상대강도용)
    index_df = None
    if enhance:
        print("  [KOSPI] 지수 데이터 로딩 중...")
        index_df = _fetch_kospi_index_ohlcv(days=300)

    fetch_days = 300 if enhance else 120

    results = []
    errors = 0
    filtered = 0
    for i, (ticker, name) in enumerate(stocks, 1):
        pct = i / len(stocks) * 100
        print(f"\r  진행: {i}/{len(stocks)} ({pct:.0f}%) - {name}        ", end="", flush=True)

        df = fetch_kospi_ohlcv(ticker, days=fetch_days, use_cache=use_cache)
        if df is None:
            errors += 1
            continue

        ok, reason = _filter_stock(df)
        if not ok:
            filtered += 1
            continue

        result = screen_stock(df, "KOSPI", enhance=enhance, index_df=index_df)
        if result and result["signal_count"] >= min_signals:
            result["score"] = round(min(result["score"] * market_adj, 100.0), 1)
            result["market"] = "KOSPI"
            result["ticker"] = ticker
            result["name"] = name
            results.append(result)

    print(f"\n  완료! (에러: {errors}건, 필터링 제외: {filtered}건)\n")
    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top]


def run_nasdaq(
    top: int,
    min_signals: int,
    use_cache: bool = True,
    market_adj: float = 1.0,
    enhance: bool = True,
) -> list[dict]:
    """NASDAQ 상위 100 종목 스크리닝."""
    import yfinance as yf

    print("\n[NASDAQ] 100개 종목 스크리닝 시작\n")

    # 지수 데이터 (상대강도용)
    index_df = None
    if enhance:
        print("  [NASDAQ] 지수 데이터 로딩 중...")
        index_df = _fetch_nasdaq_index_ohlcv(days=300)

    fetch_days = 300 if enhance else 120

    results = []
    errors = 0
    filtered = 0
    for i, ticker in enumerate(NASDAQ_100, 1):
        pct = i / len(NASDAQ_100) * 100
        print(f"\r  진행: {i}/{len(NASDAQ_100)} ({pct:.0f}%) - {ticker}        ", end="", flush=True)

        df = fetch_nasdaq_ohlcv(ticker, days=fetch_days, use_cache=use_cache)
        if df is None:
            errors += 1
            continue

        ok, reason = _filter_stock(df)
        if not ok:
            filtered += 1
            continue

        result = screen_stock(df, "NASDAQ", enhance=enhance, index_df=index_df)
        if result and result["signal_count"] >= min_signals:
            result["score"] = round(min(result["score"] * market_adj, 100.0), 1)
            result["market"] = "NASDAQ"
            result["ticker"] = ticker
            result["name"] = ticker
            results.append(result)

    # 이름 보강
    for r in results:
        try:
            info = yf.Ticker(r["ticker"]).info
            r["name"] = info.get("shortName", r["ticker"])
        except Exception:
            pass

    print(f"\n  완료! (에러: {errors}건, 필터링 제외: {filtered}건)\n")
    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top]


# ──────────────────────────────────────────────
# CLI 출력
# ──────────────────────────────────────────────

SIGNAL_LABELS = {
    "volume_spike": "거래량급증",
    "golden_cross_5_20": "골든크로스5/20",
    "golden_cross_20_60": "골든크로스20/60",
    "rsi_bounce": "RSI반등",
    "macd_crossover": "MACD크로스",
    "institutional_buying": "기관외인순매수",
    "bollinger_bounce": "볼린저반등",
    "obv_trend": "OBV상승추세",
    "stochastic_cross": "스토캐스틱크로스",
    "relative_strength": "상대강도",
}

FRESHNESS_LABELS = {0: "오늘", 1: "어제", 2: "그저께", 3: "3일전"}


def print_market_context(ctx: dict, market: str):
    """시장 컨텍스트 출력."""
    trend_str = ctx.get("trend") or "N/A"
    vix_str = f"{ctx['vix']:.1f}" if ctx["vix"] is not None else "N/A"
    adj_str = f"{ctx['adjustment']:.2f}"
    print(f"  [{market}] 지수 추세: {trend_str} | VIX: {vix_str} | 보정계수: {adj_str}")


def print_results(results: list[dict], detail: bool = False, enhance: bool = True):
    """결과 테이블 출력."""
    if not results:
        print("  조건을 충족하는 종목이 없습니다.\n")
        return

    if enhance:
        header = f" {'Rank':>4} | {'Market':<6} | {'Ticker':<8} | {'Name':<20} | {'Score':>5} | {'Signals':>7} | {'Regime':<7} | {'Close':>12}"
    else:
        header = f" {'Rank':>4} | {'Market':<6} | {'Ticker':<8} | {'Name':<20} | {'Score':>5} | {'Signals':>7} | {'Close':>12}"
    sep = "-" * len(header)
    print(sep)
    print(header)
    print(sep)
    for i, r in enumerate(results, 1):
        close_str = f"{r['close']:,.2f}" if r["market"] == "NASDAQ" else f"{r['close']:,.0f}"
        sig_str = f"{r['signal_count']}/{r['total_indicators']}"
        name = r["name"][:20]
        if enhance:
            regime = r.get("regime", "N/A")
            print(
                f" {i:>4} | {r['market']:<6} | {r['ticker']:<8} | {name:<20} | {r['score']:>5.1f} | {sig_str:>7} | {regime:<7} | {close_str:>12}"
            )
        else:
            print(
                f" {i:>4} | {r['market']:<6} | {r['ticker']:<8} | {name:<20} | {r['score']:>5.1f} | {sig_str:>7} | {close_str:>12}"
            )
        if detail:
            triggered = []
            inactive = []
            for key, (on, score, offset) in r["signals"].items():
                label = SIGNAL_LABELS.get(key, key)
                if on:
                    fresh = FRESHNESS_LABELS.get(offset, f"{offset}일전")
                    triggered.append(f"  \033[92m✓ {label} (점수: {score:.2f}, {fresh})\033[0m")
                else:
                    inactive.append(f"  \033[90m✗ {label}\033[0m")
            for line in triggered + inactive:
                print(f"       {line}")
            if enhance:
                vm = r.get("volatility_mult", 1.0)
                wa = r.get("weekly_alignment", 1.0)
                mq = r.get("momentum_quality", 1.0)
                rp = r.get("rs_penalty", 1.0)
                print(f"       \033[94m[v3.0] 변동성×{vm:.2f} | 주봉정합×{wa:.2f} | 모멘텀품질×{mq:.2f} | RS페널티×{rp:.2f}\033[0m")
            print()
    print(sep)
    print()


# ──────────────────────────────────────────────
# CSV 출력
# ──────────────────────────────────────────────

def save_csv(results: list[dict], filepath: str, enhance: bool = True):
    """결과를 CSV 파일로 저장."""
    if not results:
        print("  저장할 결과가 없습니다.")
        return

    rows = []
    for i, r in enumerate(results, 1):
        row = {
            "Rank": i,
            "Market": r["market"],
            "Ticker": r["ticker"],
            "Name": r["name"],
            "Score": r["score"],
            "SignalCount": r["signal_count"],
            "TotalIndicators": r["total_indicators"],
            "Close": r["close"],
        }
        # 백테스트 수익률 (있으면 추가)
        if "ret_5d" in r:
            row["ret_5d"] = r["ret_5d"]
            row["ret_10d"] = r["ret_10d"]
            row["ret_20d"] = r["ret_20d"]
        # v3.0 보강 컬럼
        if enhance:
            row["regime"] = r.get("regime", "")
            row["volatility_mult"] = r.get("volatility_mult", "")
            row["weekly_alignment"] = r.get("weekly_alignment", "")
            row["momentum_quality"] = r.get("momentum_quality", "")
            row["rs_penalty"] = r.get("rs_penalty", "")
        # 각 지표별 컬럼 분리
        for key in SIGNAL_LABELS:
            if key in r["signals"]:
                on, score, offset = r["signals"][key]
                row[f"{key}_active"] = on
                row[f"{key}_score"] = round(score, 3) if on else 0.0
                row[f"{key}_offset"] = offset if on else ""
            else:
                row[f"{key}_active"] = ""
                row[f"{key}_score"] = ""
                row[f"{key}_offset"] = ""
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(filepath, index=False, encoding="utf-8-sig")
    print(f"  CSV 저장 완료: {filepath} ({len(rows)}건)")


# ──────────────────────────────────────────────
# 백테스팅
# ──────────────────────────────────────────────

def run_backtest(
    market: str,
    top: int,
    backtest_days: int,
    min_signals: int,
    use_cache: bool = True,
    detail: bool = False,
    enhance: bool = True,
):
    """과거 N 거래일 전 시점에서 스크리너를 시뮬레이션하고 이후 수익률 계산."""
    mode_str = "v3.0" if enhance else "v2.0"
    print(f"\n[백테스트 {mode_str}] {backtest_days}거래일 전 시점 시뮬레이션\n")

    # 종목 목록
    if market in ("KOSPI", "ALL"):
        kospi_stocks = fetch_kospi_stocks()
    if market in ("NASDAQ", "ALL"):
        nasdaq_stocks = NASDAQ_100

    results = []

    # 지수 데이터 (enhance 모드에서 상대강도용)
    kospi_index_df = None
    nasdaq_index_df = None

    # KOSPI 백테스트
    if market in ("KOSPI", "ALL"):
        print("  [KOSPI] 백테스트 데이터 수집 중...")
        if enhance:
            kospi_index_full = _fetch_kospi_index_ohlcv(days=500)
        for i, (ticker, name) in enumerate(kospi_stocks, 1):
            print(f"\r  KOSPI 진행: {i}/{len(kospi_stocks)} - {name}        ", end="", flush=True)
            fetch_days = max(300 if enhance else 180, (backtest_days + 80) * 2)
            df = fetch_kospi_ohlcv(ticker, days=fetch_days, use_cache=use_cache)
            if df is None or len(df) < backtest_days + 60:
                continue
            # backtest_days 전 시점까지의 데이터로 스크리닝
            df_past = df.iloc[:-backtest_days]
            if len(df_past) < 60:
                continue
            # 지수도 같은 시점까지 슬라이싱
            idx_past = None
            if enhance and kospi_index_full is not None and len(kospi_index_full) > backtest_days:
                idx_past = kospi_index_full.iloc[:-backtest_days]
            result = screen_stock(df_past, "KOSPI", enhance=enhance, index_df=idx_past)
            if result and result["signal_count"] >= min_signals:
                # 이후 수익률 계산
                base_close = df_past["Close"].iloc[-1]
                remaining = df.iloc[-backtest_days:]
                ret_5 = _calc_return(remaining, base_close, 5)
                ret_10 = _calc_return(remaining, base_close, 10)
                ret_20 = _calc_return(remaining, base_close, 20)
                result["market"] = "KOSPI"
                result["ticker"] = ticker
                result["name"] = name
                result["ret_5d"] = ret_5
                result["ret_10d"] = ret_10
                result["ret_20d"] = ret_20
                results.append(result)
        print()

    # NASDAQ 백테스트
    if market in ("NASDAQ", "ALL"):
        print("  [NASDAQ] 백테스트 데이터 수집 중...")
        if enhance:
            nasdaq_index_full = _fetch_nasdaq_index_ohlcv(days=500)
        for i, ticker in enumerate(nasdaq_stocks, 1):
            print(f"\r  NASDAQ 진행: {i}/{len(nasdaq_stocks)} - {ticker}        ", end="", flush=True)
            fetch_days = max(300 if enhance else 180, (backtest_days + 80) * 2)
            df = fetch_nasdaq_ohlcv(ticker, days=fetch_days, use_cache=use_cache)
            if df is None or len(df) < backtest_days + 60:
                continue
            df_past = df.iloc[:-backtest_days]
            if len(df_past) < 60:
                continue
            idx_past = None
            if enhance and nasdaq_index_full is not None and len(nasdaq_index_full) > backtest_days:
                idx_past = nasdaq_index_full.iloc[:-backtest_days]
            result = screen_stock(df_past, "NASDAQ", enhance=enhance, index_df=idx_past)
            if result and result["signal_count"] >= min_signals:
                base_close = df_past["Close"].iloc[-1]
                remaining = df.iloc[-backtest_days:]
                ret_5 = _calc_return(remaining, base_close, 5)
                ret_10 = _calc_return(remaining, base_close, 10)
                ret_20 = _calc_return(remaining, base_close, 20)
                result["market"] = "NASDAQ"
                result["ticker"] = ticker
                result["name"] = ticker
                result["ret_5d"] = ret_5
                result["ret_10d"] = ret_10
                result["ret_20d"] = ret_20
                results.append(result)
        print()

    results.sort(key=lambda x: x["score"], reverse=True)
    results = results[:top]

    # 백테스트 결과 출력
    _print_backtest_results(results, backtest_days, detail=detail, enhance=enhance)
    return results


def _calc_return(remaining_df: pd.DataFrame, base_close: float, days: int) -> float | None:
    """base_close 대비 N일 후 수익률(%) 계산."""
    if len(remaining_df) < days:
        return None
    future_close = remaining_df["Close"].iloc[days - 1]
    return round((future_close - base_close) / base_close * 100, 2)


def _print_backtest_results(results: list[dict], backtest_days: int, detail: bool = False, enhance: bool = True):
    """백테스트 결과 출력."""
    if not results:
        print("  백테스트 조건을 충족하는 종목이 없습니다.\n")
        return

    mode_str = "v3.0" if enhance else "v2.0"
    print(f"\n[백테스트 {mode_str}] {backtest_days}거래일 전 스크리너 결과 → 이후 수익률")

    if enhance:
        header = f" {'Rank':>4} | {'Ticker':<8} | {'Name':<16} | {'Score':>5} | {'Regime':<7} | {'5일후':>7} | {'10일후':>7} | {'20일후':>7}"
    else:
        header = f" {'Rank':>4} | {'Ticker':<8} | {'Name':<16} | {'Score':>5} | {'5일후':>7} | {'10일후':>7} | {'20일후':>7}"
    sep = "-" * len(header)
    print(sep)
    print(header)
    print(sep)

    ret_5_list, ret_10_list, ret_20_list = [], [], []

    for i, r in enumerate(results, 1):
        name = r["name"][:16]
        r5 = f"{r['ret_5d']:+.1f}%" if r["ret_5d"] is not None else "N/A"
        r10 = f"{r['ret_10d']:+.1f}%" if r["ret_10d"] is not None else "N/A"
        r20 = f"{r['ret_20d']:+.1f}%" if r["ret_20d"] is not None else "N/A"
        if enhance:
            regime = r.get("regime", "N/A")
            print(f" {i:>4} | {r['ticker']:<8} | {name:<16} | {r['score']:>5.1f} | {regime:<7} | {r5:>7} | {r10:>7} | {r20:>7}")
        else:
            print(f" {i:>4} | {r['ticker']:<8} | {name:<16} | {r['score']:>5.1f} | {r5:>7} | {r10:>7} | {r20:>7}")

        if detail and "signals" in r:
            triggered = []
            inactive = []
            for key, (on, score, offset) in r["signals"].items():
                label = SIGNAL_LABELS.get(key, key)
                if on:
                    fresh = FRESHNESS_LABELS.get(offset, f"{offset}일전")
                    triggered.append(f"  \033[92m✓ {label} (점수: {score:.2f}, {fresh})\033[0m")
                else:
                    inactive.append(f"  \033[90m✗ {label}\033[0m")
            for line in triggered + inactive:
                print(f"       {line}")
            if enhance:
                vm = r.get("volatility_mult", 1.0)
                wa = r.get("weekly_alignment", 1.0)
                mq = r.get("momentum_quality", 1.0)
                rp = r.get("rs_penalty", 1.0)
                print(f"       \033[94m[v3.0] 변동성×{vm:.2f} | 주봉정합×{wa:.2f} | 모멘텀품질×{mq:.2f} | RS페널티×{rp:.2f}\033[0m")
            print()

        if r["ret_5d"] is not None:
            ret_5_list.append(r["ret_5d"])
        if r["ret_10d"] is not None:
            ret_10_list.append(r["ret_10d"])
        if r["ret_20d"] is not None:
            ret_20_list.append(r["ret_20d"])

    print(sep)
    avg5 = f"{np.mean(ret_5_list):+.1f}%" if ret_5_list else "N/A"
    avg10 = f"{np.mean(ret_10_list):+.1f}%" if ret_10_list else "N/A"
    avg20 = f"{np.mean(ret_20_list):+.1f}%" if ret_20_list else "N/A"
    if enhance:
        print(f" {'':>4}   {'평균':^8}   {'':^16}   {'':>5}   {'':^7} | {avg5:>7} | {avg10:>7} | {avg20:>7}")
    else:
        print(f" {'':>4}   {'평균':^8}   {'':^16}   {'':>5} | {avg5:>7} | {avg10:>7} | {avg20:>7}")
    print(sep)
    print()


# ──────────────────────────────────────────────
# 메인
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="퀀트 주식 스크리너 v3.0")
    parser.add_argument("--market", choices=["KOSPI", "NASDAQ", "ALL"], default="ALL", help="스크리닝 대상 시장")
    parser.add_argument("--top", type=int, default=10, help="상위 N개 종목 출력")
    parser.add_argument("--min-signals", type=int, default=2, help="최소 신호 개수")
    parser.add_argument("--detail", action="store_true", help="종목별 신호 상세 출력")
    parser.add_argument("--output", type=str, default=None, help="CSV 파일로 결과 저장 (예: results.csv)")
    parser.add_argument("--no-cache", action="store_true", help="캐시 무시하고 새로 데이터 수집")
    parser.add_argument("--backtest", type=int, default=0, help="N 거래일 전 시점 백테스팅")
    parser.add_argument("--no-enhance", action="store_true", help="v2.0 호환 모드 (A/B 비교용)")
    args = parser.parse_args()

    use_cache = not args.no_cache
    enhance = not args.no_enhance
    version = "v3.0" if enhance else "v2.0 (호환)"

    print("=" * 60)
    print(f"  퀀트 주식 스크리너 {version}")
    print(f"  실행 시각: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  시장: {args.market} | 상위: {args.top}개 | 최소 신호: {args.min_signals}개")
    if enhance:
        print("  모드: v3.0 강화 (레짐감지/상대강도/변동성/멀티타임프레임/모멘텀품질)")
    if args.backtest > 0:
        print(f"  백테스팅: {args.backtest}거래일 전")
    print("=" * 60)

    # 오래된 캐시 정리
    _cleanup_old_cache()

    start_time = time.time()

    # 백테스팅 모드
    if args.backtest > 0:
        results = run_backtest(
            args.market, args.top, args.backtest, args.min_signals,
            use_cache=use_cache, detail=args.detail, enhance=enhance,
        )
        elapsed = time.time() - start_time
        print(f"  총 소요 시간: {elapsed:.1f}초\n")
        if args.output and results:
            save_csv(results, args.output, enhance=enhance)
        return

    # 시장 컨텍스트 수집
    print("\n  시장 컨텍스트 분석 중...")
    market_contexts = {}
    if args.market in ("KOSPI", "ALL"):
        ctx = get_market_context("KOSPI")
        market_contexts["KOSPI"] = ctx
        print_market_context(ctx, "KOSPI")
    if args.market in ("NASDAQ", "ALL"):
        ctx = get_market_context("NASDAQ")
        market_contexts["NASDAQ"] = ctx
        print_market_context(ctx, "NASDAQ")
    print()

    # 스크리닝
    all_results = []

    if args.market in ("KOSPI", "ALL"):
        adj = market_contexts.get("KOSPI", {}).get("adjustment", 1.0)
        all_results.extend(
            run_kospi(
                args.top * 2 if args.market == "ALL" else args.top,
                args.min_signals, use_cache=use_cache, market_adj=adj, enhance=enhance,
            )
        )

    if args.market in ("NASDAQ", "ALL"):
        adj = market_contexts.get("NASDAQ", {}).get("adjustment", 1.0)
        all_results.extend(
            run_nasdaq(
                args.top * 2 if args.market == "ALL" else args.top,
                args.min_signals, use_cache=use_cache, market_adj=adj, enhance=enhance,
            )
        )

    if args.market == "ALL":
        all_results.sort(key=lambda x: x["score"], reverse=True)
        all_results = all_results[: args.top]

    elapsed = time.time() - start_time
    print(f"  총 소요 시간: {elapsed:.1f}초")
    print_results(all_results, detail=args.detail, enhance=enhance)

    # CSV 저장
    if args.output:
        save_csv(all_results, args.output, enhance=enhance)


if __name__ == "__main__":
    main()
