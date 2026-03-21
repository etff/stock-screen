"""퀀트 주식 스크리너 v3.0 - 프로 애널리스트 기법 보강."""

import argparse
import logging
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd

from fetcher import (
    cleanup_old_cache,
    fetch_kospi_index_ohlcv,
    fetch_kospi_ohlcv,
    fetch_kospi_ohlcv_batch,
    fetch_nasdaq_index_ohlcv,
    fetch_nasdaq_ohlcv,
    fetch_nasdaq_ohlcv_batch,
    get_kospi_stocks,
    get_market_context,
    get_nasdaq_stocks,
    NASDAQ_100,
)
from formatter import (
    print_backtest_results,
    print_market_context,
    print_results,
    save_csv,
)
from indicators import (
    calc_rs_ratio,
    calc_volatility_multiplier,
    check_bollinger_bounce,
    check_golden_cross,
    check_institutional_buying,
    check_macd_crossover,
    check_momentum_quality,
    check_obv_trend,
    check_relative_strength,
    check_rsi_bounce,
    check_stochastic_cross,
    check_volume_spike,
    check_weekly_alignment,
    compute_total_score,
    detect_regime,
)

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# 종목 필터링
# ──────────────────────────────────────────────

def _filter_stock(df: pd.DataFrame) -> tuple[bool, str]:
    """종목 필터링. (통과 여부, 사유) 반환."""
    if len(df) < 60:
        return False, "데이터 부족 (60일 미만)"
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
    """종목 하나에 대해 지표 평가 후 스코어 반환."""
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

    regime = "BULL"
    vol_mult = 1.0
    weekly_align = 1.0
    momentum_qual = 1.0
    rs_penalty = 1.0
    rs_ratio = 1.0

    if enhance:
        regime = detect_regime(df)
        signals["relative_strength"] = check_relative_strength(df, index_df)
        rs_ratio = calc_rs_ratio(df, index_df)
        vol_mult = calc_volatility_multiplier(df)

    score, sig_count = compute_total_score(
        signals, market, regime=regime, vol_mult=vol_mult, enhance=enhance
    )

    total_indicators = 10 if (enhance and market == "KOSPI") else (
        9 if (enhance or market == "KOSPI") else 8
    )

    if enhance:
        if rs_ratio < 0.8:
            rs_penalty = 0.7
            score = round(score * rs_penalty, 1)
        weekly_align = check_weekly_alignment(df)
        score = round(min(score * weekly_align, 100.0), 1)
        momentum_qual = check_momentum_quality(df)
        score = round(min(score * momentum_qual, 100.0), 1)

    result = {
        "score": score,
        "signal_count": sig_count,
        "total_indicators": total_indicators,
        "close": df["Close"].iloc[-1],
        "signals": signals,
    }

    if enhance:
        result["regime"] = regime
        result["volatility_mult"] = round(vol_mult, 2)
        result["weekly_alignment"] = round(weekly_align, 2)
        result["momentum_quality"] = round(momentum_qual, 2)
        result["rs_penalty"] = round(rs_penalty, 2)

    return result


# ──────────────────────────────────────────────
# 통합 스크리닝
# ──────────────────────────────────────────────

def run_screening(
    market: str,
    top: int,
    min_signals: int,
    use_cache: bool = True,
    market_adj: float = 1.0,
    enhance: bool = True,
    dynamic_list: bool = False,
) -> list[dict]:
    """시장별 종목 스크리닝 (KOSPI/NASDAQ 통합)."""
    # 종목 리스트 및 fetch 설정
    if market == "KOSPI":
        raw_stocks = get_kospi_stocks(dynamic=dynamic_list)
        stocks = [(t, n) for t, n in raw_stocks]  # (ticker, name)
        fetch_func = fetch_kospi_ohlcv
        batch_func = fetch_kospi_ohlcv_batch
        index_fetcher = fetch_kospi_index_ohlcv
    else:
        raw_tickers = get_nasdaq_stocks()
        stocks = [(t, t) for t in raw_tickers]  # (ticker, ticker as name)
        fetch_func = fetch_nasdaq_ohlcv
        batch_func = fetch_nasdaq_ohlcv_batch
        index_fetcher = fetch_nasdaq_index_ohlcv

    print(f"\n[{market}] {len(stocks)}개 종목 스크리닝 시작\n")

    # 지수 데이터 (상대강도용)
    index_df = None
    if enhance:
        print(f"  [{market}] 지수 데이터 로딩 중...")
        index_df = index_fetcher(days=300)

    fetch_days = 300 if enhance else 120

    # 배치 수집
    print(f"  [{market}] 데이터 병렬 수집 중...")
    if market == "KOSPI":
        data_map = batch_func(stocks, days=fetch_days, use_cache=use_cache)
    else:
        data_map = batch_func([t for t, _ in stocks], days=fetch_days, use_cache=use_cache)
    print(f"  [{market}] {len(data_map)}개 종목 데이터 수집 완료")

    results = []
    errors = 0
    filtered = 0
    for i, (ticker, name) in enumerate(stocks, 1):
        df = data_map.get(ticker)
        if df is None:
            errors += 1
            continue

        ok, reason = _filter_stock(df)
        if not ok:
            filtered += 1
            logger.debug("필터링 제외: %s (%s) - %s", ticker, name, reason)
            continue

        result = screen_stock(df, market, enhance=enhance, index_df=index_df)
        if result and result["signal_count"] >= min_signals:
            result["score"] = round(min(result["score"] * market_adj, 100.0), 1)
            result["market"] = market
            result["ticker"] = ticker
            result["name"] = name
            results.append(result)

    # NASDAQ 이름 보강
    if market == "NASDAQ":
        import yfinance as yf
        for r in results:
            try:
                info = yf.Ticker(r["ticker"]).info
                r["name"] = info.get("shortName", r["ticker"])
            except Exception:
                pass

    print(f"  완료! (에러: {errors}건, 필터링 제외: {filtered}건)\n")
    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top]


# ──────────────────────────────────────────────
# 백테스팅
# ──────────────────────────────────────────────

def _calc_return(remaining_df: pd.DataFrame, base_close: float, days: int) -> float | None:
    """base_close 대비 N일 후 수익률(%) 계산."""
    if len(remaining_df) < days:
        return None
    future_close = remaining_df["Close"].iloc[days - 1]
    return round((future_close - base_close) / base_close * 100, 2)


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

    if market in ("KOSPI", "ALL"):
        kospi_stocks = get_kospi_stocks()
    if market in ("NASDAQ", "ALL"):
        nasdaq_stocks = NASDAQ_100

    results = []

    kospi_index_full = None
    nasdaq_index_full = None

    # KOSPI 백테스트
    if market in ("KOSPI", "ALL"):
        print("  [KOSPI] 백테스트 데이터 수집 중...")
        if enhance:
            kospi_index_full = fetch_kospi_index_ohlcv(days=500)
        for i, (ticker, name) in enumerate(kospi_stocks, 1):
            print(f"\r  KOSPI 진행: {i}/{len(kospi_stocks)} - {name}        ", end="", flush=True)
            fetch_days = max(300 if enhance else 180, (backtest_days + 80) * 2)
            df = fetch_kospi_ohlcv(ticker, days=fetch_days, use_cache=use_cache)
            if df is None or len(df) < backtest_days + 60:
                continue
            df_past = df.iloc[:-backtest_days]
            if len(df_past) < 60:
                continue
            idx_past = None
            if enhance and kospi_index_full is not None and len(kospi_index_full) > backtest_days:
                idx_past = kospi_index_full.iloc[:-backtest_days]
            result = screen_stock(df_past, "KOSPI", enhance=enhance, index_df=idx_past)
            if result and result["signal_count"] >= min_signals:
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
            nasdaq_index_full = fetch_nasdaq_index_ohlcv(days=500)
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

    print_backtest_results(results, backtest_days, detail=detail, enhance=enhance)
    return results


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
    parser.add_argument("-v", "--verbose", action="store_true", help="상세 로그 출력")
    parser.add_argument("--dynamic-list", action="store_true", help="동적 종목 리스트 사용 (KOSPI)")
    args = parser.parse_args()

    # 로깅 설정
    log_level = logging.DEBUG if args.verbose else logging.WARNING
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )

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
    if args.dynamic_list:
        print("  동적 종목 리스트 사용")
    print("=" * 60)

    cleanup_old_cache()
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
            run_screening(
                "KOSPI",
                args.top * 2 if args.market == "ALL" else args.top,
                args.min_signals,
                use_cache=use_cache,
                market_adj=adj,
                enhance=enhance,
                dynamic_list=args.dynamic_list,
            )
        )

    if args.market in ("NASDAQ", "ALL"):
        adj = market_contexts.get("NASDAQ", {}).get("adjustment", 1.0)
        all_results.extend(
            run_screening(
                "NASDAQ",
                args.top * 2 if args.market == "ALL" else args.top,
                args.min_signals,
                use_cache=use_cache,
                market_adj=adj,
                enhance=enhance,
            )
        )

    if args.market == "ALL":
        all_results.sort(key=lambda x: x["score"], reverse=True)
        all_results = all_results[: args.top]

    elapsed = time.time() - start_time
    print(f"  총 소요 시간: {elapsed:.1f}초")
    print_results(all_results, detail=args.detail, enhance=enhance)

    if args.output:
        save_csv(all_results, args.output, enhance=enhance)


if __name__ == "__main__":
    main()
