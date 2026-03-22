"""퀀트 주식 스크리너 v3.0 - 프로 애널리스트 기법 보강."""

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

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
from tv_adapter import get_tv_universe
from fd_adapter import build_fd_commentary

logger = logging.getLogger(__name__)
RESULTS_DIR = Path(__file__).parent / ".cache"


def _snapshot_path(market: str, enhance: bool) -> Path:
    mode = "v3" if enhance else "v2"
    return RESULTS_DIR / f"last_top10_{market}_{mode}.json"


def _save_snapshot(results: list[dict], market: str, enhance: bool):
    try:
        RESULTS_DIR.mkdir(exist_ok=True)
        payload = {
            "saved_at": datetime.now().isoformat(),
            "market": market,
            "enhance": enhance,
            "top": [
                {
                    "rank": i,
                    "market": r.get("market"),
                    "ticker": r.get("ticker"),
                    "name": r.get("name"),
                    "score": r.get("score"),
                    "regime": r.get("regime"),
                }
                for i, r in enumerate(results[:10], 1)
            ],
        }
        _snapshot_path(market, enhance).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except Exception as e:
        logger.debug("스냅샷 저장 실패: %s", e)


def _load_snapshot(market: str, enhance: bool) -> dict | None:
    path = _snapshot_path(market, enhance)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        logger.debug("스냅샷 로드 실패: %s", e)
        return None


def _append_screen_history(results: list[dict], market: str, enhance: bool):
    """Top10 결과를 일자별로 누적 저장 (검증용)."""
    if not results:
        return

    path = RESULTS_DIR / "screen_history.csv"
    today = datetime.now().strftime("%Y-%m-%d")
    rows = []
    for i, r in enumerate(results[:10], 1):
        rows.append(
            {
                "date": today,
                "rank": i,
                "market_scope": market,
                "mode": "v3" if enhance else "v2",
                "market": r.get("market"),
                "ticker": r.get("ticker"),
                "name": r.get("name"),
                "score": r.get("score"),
                "regime": r.get("regime", ""),
                "close": r.get("close"),
            }
        )

    new_df = pd.DataFrame(rows)
    if path.exists():
        old_df = pd.read_csv(path)
        old_df = old_df[
            ~(
                (old_df["date"] == today)
                & (old_df["market_scope"] == market)
                & (old_df["mode"] == ("v3" if enhance else "v2"))
            )
        ]
        out = pd.concat([old_df, new_df], ignore_index=True)
    else:
        out = new_df

    out.to_csv(path, index=False, encoding="utf-8-sig")


def _print_validation_kpi(market: str, enhance: bool):
    """누적 스크리닝 이력으로 간단 KPI 출력(가능한 데이터만)."""
    path = RESULTS_DIR / "screen_history.csv"
    if not path.exists():
        return

    try:
        df = pd.read_csv(path)
    except Exception:
        return

    if df.empty:
        return

    mode = "v3" if enhance else "v2"
    df = df[(df["market_scope"] == market) & (df["mode"] == mode)].copy()
    if len(df) < 20:
        return

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "close", "ticker", "score"]).copy()
    if df.empty:
        return

    df = df.sort_values(["ticker", "date"])
    df["next_close"] = df.groupby("ticker")["close"].shift(-1)
    df["ret_next"] = (df["next_close"] - df["close"]) / df["close"] * 100
    eval_df = df.dropna(subset=["ret_next"]).copy()
    if len(eval_df) < 10:
        return

    win_rate = (eval_df["ret_next"] > 0).mean() * 100
    avg_ret = eval_df["ret_next"].mean()
    gross_profit = eval_df.loc[eval_df["ret_next"] > 0, "ret_next"].sum()
    gross_loss = -eval_df.loc[eval_df["ret_next"] < 0, "ret_next"].sum()
    pf = (gross_profit / gross_loss) if gross_loss > 0 else np.nan

    def _score_bucket(s: float) -> str:
        if s >= 90:
            return "90+"
        if s >= 80:
            return "80-89"
        if s >= 70:
            return "70-79"
        return "<70"

    eval_df["score_bucket"] = eval_df["score"].apply(_score_bucket)
    by_bucket = eval_df.groupby("score_bucket")["ret_next"].agg(["count", "mean"])
    by_regime = eval_df.groupby("regime")["ret_next"].agg(["count", "mean"])

    print("\n[검증 KPI - 누적(다음 출현일 기준)]")
    print(
        f"- 표본수: {len(eval_df)} | 승률: {win_rate:.1f}% | 평균수익: {avg_ret:+.2f}%"
        + (f" | PF: {pf:.2f}" if not np.isnan(pf) else " | PF: N/A")
    )

    if not by_bucket.empty:
        print("- 점수구간 평균수익:")
        for bucket in ["90+", "80-89", "70-79", "<70"]:
            if bucket in by_bucket.index:
                row = by_bucket.loc[bucket]
                print(f"  · {bucket}: {int(row['count'])}건, {row['mean']:+.2f}%")

    if not by_regime.empty:
        print("- 레짐별 평균수익:")
        for regime in ["BULL", "RANGING", "BEAR"]:
            if regime in by_regime.index:
                row = by_regime.loc[regime]
                print(f"  · {regime}: {int(row['count'])}건, {row['mean']:+.2f}%")


def _print_outlook_comment(results: list[dict], prev_snapshot: dict | None):
    if not results:
        return

    top10 = results[:10]
    regime_counts = {"BULL": 0, "RANGING": 0, "BEAR": 0}
    kospi_cnt = 0
    nasdaq_cnt = 0
    defensive = {"PEP", "CMCSA", "AMGN", "ADP", "PAYX", "QCOM"}
    defensive_cnt = 0

    for r in top10:
        regime = r.get("regime")
        if regime in regime_counts:
            regime_counts[regime] += 1
        if r.get("market") == "KOSPI":
            kospi_cnt += 1
        if r.get("market") == "NASDAQ":
            nasdaq_cnt += 1
        if r.get("ticker") in defensive:
            defensive_cnt += 1

    print("\n[전망 코멘트]")
    if regime_counts["BULL"] >= 6:
        print("- 레짐상 BULL 비중이 높아 단기 모멘텀 우위 구간으로 보입니다.")
    elif regime_counts["BEAR"] >= 5:
        print("- BEAR 비중이 높아 보수적 대응(분할·리스크 관리) 우선이 유리해 보입니다.")
    else:
        print("- BULL/BEAR 혼재 구간으로, 지수 추종보다 선별 접근이 유리해 보입니다.")

    if defensive_cnt >= 4:
        print("- 상위권에 방어/퀄리티 성격 종목이 많아 변동성 경계 심리가 반영된 흐름입니다.")

    print(f"- 상위10 시장 분포: KOSPI {kospi_cnt} / NASDAQ {nasdaq_cnt}")

    if prev_snapshot and prev_snapshot.get("top"):
        prev_map = {x.get("ticker"): x for x in prev_snapshot["top"]}
        curr_tickers = [x.get("ticker") for x in top10]
        prev_tickers = [x.get("ticker") for x in prev_snapshot["top"]]

        new_in = [t for t in curr_tickers if t not in prev_map]
        dropped = [t for t in prev_tickers if t not in curr_tickers]

        rank_up = []
        rank_down = []
        for i, t in enumerate(curr_tickers, 1):
            if t in prev_map:
                prev_rank = int(prev_map[t].get("rank", i))
                diff = prev_rank - i
                if diff >= 2:
                    rank_up.append(f"{t}(▲{diff})")
                elif diff <= -2:
                    rank_down.append(f"{t}(▼{abs(diff)})")

        print("\n[전일 대비 변화]")
        print(f"- 신규 진입: {', '.join(new_in[:5]) if new_in else '없음'}")
        print(f"- 이탈: {', '.join(dropped[:5]) if dropped else '없음'}")
        print(f"- 순위 상승(2칸↑): {', '.join(rank_up[:5]) if rank_up else '없음'}")
        print(f"- 순위 하락(2칸↓): {', '.join(rank_down[:5]) if rank_down else '없음'}")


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
    source: str = "classic",
    tv_limit: int = 120,
) -> list[dict]:
    """시장별 종목 스크리닝 (KOSPI/NASDAQ 통합)."""
    # 종목 리스트 및 fetch 설정
    if market == "KOSPI":
        if source == "tv":
            tv_stocks = get_tv_universe("KOSPI", limit=tv_limit)
            if tv_stocks:
                stocks = tv_stocks
                print(f"  [KOSPI] TradingView 후보군 사용: {len(stocks)}개")
            else:
                print("  [KOSPI] TradingView 후보군 조회 실패/부족 → 기존 리스트 폴백")
                stocks = get_kospi_stocks(dynamic=dynamic_list)
        else:
            stocks = get_kospi_stocks(dynamic=dynamic_list)

        stocks = [(t, n) for t, n in stocks]  # (ticker, name)
        batch_func = fetch_kospi_ohlcv_batch
        index_fetcher = fetch_kospi_index_ohlcv
    else:
        if source == "tv":
            tv_stocks = get_tv_universe("NASDAQ", limit=tv_limit)
            if tv_stocks:
                stocks = tv_stocks
                print(f"  [NASDAQ] TradingView 후보군 사용: {len(stocks)}개")
            else:
                print("  [NASDAQ] TradingView 후보군 조회 실패/부족 → 기존 리스트 폴백")
                raw_tickers = get_nasdaq_stocks()
                stocks = [(t, t) for t in raw_tickers]
        else:
            raw_tickers = get_nasdaq_stocks()
            stocks = [(t, t) for t in raw_tickers]

        stocks = [(t, n) for t, n in stocks]  # (ticker, name)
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
    parser.add_argument("--source", choices=["classic", "tv"], default="classic", help="종목 유니버스 소스 (classic|tv)")
    parser.add_argument("--tv-limit", type=int, default=120, help="TradingView 후보군 최대 개수")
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
    if args.source == "tv":
        print(f"  유니버스 소스: TradingView (limit={args.tv_limit})")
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
    prev_snapshot = _load_snapshot(args.market, enhance)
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
                source=args.source,
                tv_limit=args.tv_limit,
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
                source=args.source,
                tv_limit=args.tv_limit,
            )
        )

    if args.market == "ALL":
        all_results.sort(key=lambda x: x["score"], reverse=True)
        all_results = all_results[: args.top]

    elapsed = time.time() - start_time
    print(f"  총 소요 시간: {elapsed:.1f}초")
    print_results(all_results, detail=args.detail, enhance=enhance)

    fd_lines = build_fd_commentary(all_results, max_items=3)
    if fd_lines:
        print("\n[재무/뉴스 보조코멘트]")
        for line in fd_lines:
            print(line)

    _print_outlook_comment(all_results, prev_snapshot)
    _append_screen_history(all_results, args.market, enhance)
    _print_validation_kpi(args.market, enhance)
    _save_snapshot(all_results, args.market, enhance)

    if args.output:
        save_csv(all_results, args.output, enhance=enhance)


if __name__ == "__main__":
    main()
