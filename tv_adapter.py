"""TradingView Screener 연동 어댑터 (선택 기능)."""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)


def _to_symbol_rows(df: pd.DataFrame) -> list[tuple[str, str, str, float, float]]:
    """DataFrame에서 (exchange, symbol, name, market_cap, volume) 추출."""
    rows: list[tuple[str, str, str, float, float]] = []
    if df is None or df.empty:
        return rows

    for _, row in df.iterrows():
        ticker = str(row.get("ticker") or row.get("symbol") or row.get("name") or "").strip()
        name = str(row.get("description") or row.get("name") or ticker).strip()
        exchange = ""
        symbol = ticker

        if ":" in ticker:
            exchange, symbol = ticker.split(":", 1)

        if not symbol:
            continue

        market_cap = row.get("market_cap_basic")
        volume = row.get("volume")
        try:
            market_cap = float(market_cap) if market_cap is not None else 0.0
        except Exception:
            market_cap = 0.0
        try:
            volume = float(volume) if volume is not None else 0.0
        except Exception:
            volume = 0.0

        rows.append((exchange.upper(), symbol.upper(), name, market_cap, volume))

    return rows


def _query_tv(markets: list[str], limit: int) -> pd.DataFrame | None:
    """TradingView query 실행. 실패 시 None 반환."""
    try:
        from tradingview_screener import Query
    except Exception as e:
        logger.info("tradingview_screener 미설치 또는 import 실패: %s", e)
        return None

    errors = []
    for m in markets:
        try:
            q = Query()
            if hasattr(q, "set_markets"):
                q = q.set_markets(m)
            _, df = (
                q.select("name", "close", "volume", "market_cap_basic", "relative_volume_10d_calc")
                .order_by("relative_volume_10d_calc", ascending=False)
                .limit(limit)
                .get_scanner_data()
            )
            if df is not None and not df.empty:
                return df
        except Exception as e:
            errors.append(f"{m}: {e}")
            continue

    if errors:
        logger.info("TradingView 질의 실패(모든 market 후보): %s", " | ".join(errors))
    return None


def get_tv_universe(market: str, limit: int = 120) -> list[tuple[str, str]]:
    """TradingView 기반 후보군 반환.

    Returns:
        KOSPI: [(ticker6, name), ...]
        NASDAQ: [(ticker, name), ...]
    """
    market = market.upper()

    if market == "KOSPI":
        # 설치/버전에 따라 시장 문자열이 달라질 수 있어 후보 순회
        df = _query_tv(["korea", "south-korea", "kr"], limit)
        rows = _to_symbol_rows(df) if df is not None else []

        out: list[tuple[str, str]] = []
        for exchange, symbol, name, market_cap, volume in rows:
            if exchange not in {"KRX", "KOSPI", "KOREA"} and not symbol.isdigit():
                continue
            # KRX 종목코드 6자리 숫자만 사용
            if symbol.isdigit() and len(symbol) == 6:
                out.append((symbol, name))

        # 중복 제거(순서 유지)
        seen = set()
        uniq = []
        for t, n in out:
            if t in seen:
                continue
            seen.add(t)
            uniq.append((t, n))
        return uniq[:limit]

    if market == "NASDAQ":
        df = _query_tv(["america", "us"], limit * 3)
        rows = _to_symbol_rows(df) if df is not None else []

        # 품질 필터 (초소형주/저유동성 제거)
        min_mcap = 2_000_000_000.0   # 20억 달러
        min_volume = 500_000.0

        out: list[tuple[str, str]] = []
        for exchange, symbol, name, market_cap, volume in rows:
            if exchange != "NASDAQ" or not symbol.isalnum():
                continue
            if market_cap < min_mcap:
                continue
            if volume < min_volume:
                continue
            out.append((symbol, name))

        seen = set()
        uniq = []
        for t, n in out:
            if t in seen:
                continue
            seen.add(t)
            uniq.append((t, n))
        return uniq[:limit]

    return []
