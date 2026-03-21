"""콘솔 출력 + CSV 저장 + 백테스트 리스크 지표 모듈."""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# 라벨 상수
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


# ──────────────────────────────────────────────
# 콘솔 출력
# ──────────────────────────────────────────────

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
        if "ret_5d" in r:
            row["ret_5d"] = r["ret_5d"]
            row["ret_10d"] = r["ret_10d"]
            row["ret_20d"] = r["ret_20d"]
        if enhance:
            row["regime"] = r.get("regime", "")
            row["volatility_mult"] = r.get("volatility_mult", "")
            row["weekly_alignment"] = r.get("weekly_alignment", "")
            row["momentum_quality"] = r.get("momentum_quality", "")
            row["rs_penalty"] = r.get("rs_penalty", "")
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
# 백테스트 리스크 지표
# ──────────────────────────────────────────────

def calc_backtest_metrics(returns: list[float]) -> dict:
    """백테스트 수익률 리스트에서 리스크 지표 계산.

    Returns:
        dict with keys: avg, win_rate, sharpe, mdd
    """
    if not returns:
        return {"avg": None, "win_rate": None, "sharpe": None, "mdd": None}

    arr = np.array(returns)
    avg = float(np.mean(arr))
    win_rate = float(np.sum(arr > 0) / len(arr) * 100)

    # 샤프 비율 (무위험 수익률 0 가정, 수익률이 %단위이므로 그대로 사용)
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    sharpe = float(avg / std) if std > 0 else 0.0

    # MDD: 누적 수익률 기반 최대 낙폭
    cumulative = np.cumprod(1 + arr / 100)
    running_max = np.maximum.accumulate(cumulative)
    drawdowns = (cumulative - running_max) / running_max * 100
    mdd = float(np.min(drawdowns))

    return {"avg": round(avg, 2), "win_rate": round(win_rate, 1), "sharpe": round(sharpe, 2), "mdd": round(mdd, 2)}


# ──────────────────────────────────────────────
# 백테스트 출력
# ──────────────────────────────────────────────

def print_backtest_results(results: list[dict], backtest_days: int, detail: bool = False, enhance: bool = True):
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

    # 리스크 지표 요약
    _print_risk_summary(ret_5_list, ret_10_list, ret_20_list)
    print()


def _print_risk_summary(ret_5: list, ret_10: list, ret_20: list):
    """백테스트 리스크 지표 요약 출력."""
    metrics = {}
    for label, rets in [("5일", ret_5), ("10일", ret_10), ("20일", ret_20)]:
        metrics[label] = calc_backtest_metrics(rets)

    has_data = any(m["avg"] is not None for m in metrics.values())
    if not has_data:
        return

    print(f"\n  {'[리스크 지표]':^40}")
    print(f"  {'기간':>6} | {'평균':>7} | {'승률':>6} | {'샤프':>6} | {'MDD':>7}")
    print(f"  {'-'*6}-+-{'-'*7}-+-{'-'*6}-+-{'-'*6}-+-{'-'*7}")
    for label, m in metrics.items():
        if m["avg"] is None:
            print(f"  {label:>6} | {'N/A':>7} | {'N/A':>6} | {'N/A':>6} | {'N/A':>7}")
        else:
            print(f"  {label:>6} | {m['avg']:>+6.1f}% | {m['win_rate']:>5.1f}% | {m['sharpe']:>6.2f} | {m['mdd']:>+6.1f}%")
