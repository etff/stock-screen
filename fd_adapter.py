"""Financial Datasets API 보조 코멘트 어댑터 (옵션)."""

from __future__ import annotations

import os
from typing import Any

import requests

BASE_URL = os.getenv("FINANCIAL_DATASETS_BASE_URL", "https://api.financialdatasets.ai")
API_KEY = os.getenv("FINANCIAL_DATASETS_API_KEY", "")


def _headers() -> dict[str, str]:
    return {
        "Authorization": f"Bearer {API_KEY}",
        "X-API-KEY": API_KEY,
    }


def _pick_list(payload: Any) -> list[dict]:
    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)]
    if isinstance(payload, dict):
        for key in ("data", "results", "items", "news", "statements"):
            val = payload.get(key)
            if isinstance(val, list):
                return [x for x in val if isinstance(x, dict)]
    return []


def _try_get(paths: list[str], params: dict) -> Any | None:
    if not API_KEY:
        return None

    for p in paths:
        url = f"{BASE_URL.rstrip('/')}{p}"
        try:
            r = requests.get(url, headers=_headers(), params=params, timeout=5)
            if r.status_code == 200:
                return r.json()
        except Exception:
            continue
    return None


def _news_headline(ticker: str) -> str | None:
    payload = _try_get(
        ["/company/news", "/news/company", "/company-news"],
        {"ticker": ticker, "symbol": ticker, "limit": 1},
    )
    rows = _pick_list(payload)
    if not rows:
        return None
    row = rows[0]
    return row.get("title") or row.get("headline") or row.get("summary")


def _income_trend(ticker: str) -> str | None:
    payload = _try_get(
        ["/financials/income-statements", "/income-statements"],
        {"ticker": ticker, "symbol": ticker, "limit": 2},
    )
    rows = _pick_list(payload)
    if len(rows) < 2:
        return None

    def _rev(x: dict) -> float | None:
        for k in ("revenue", "total_revenue", "revenues"):
            v = x.get(k)
            if isinstance(v, (int, float)):
                return float(v)
        return None

    cur = _rev(rows[0])
    prev = _rev(rows[1])
    if not cur or not prev or prev == 0:
        return None

    pct = (cur - prev) / prev * 100
    direction = "증가" if pct >= 0 else "감소"
    return f"매출 {direction}({pct:+.1f}%)"


def build_fd_commentary(results: list[dict], max_items: int = 3) -> list[str]:
    """상위 종목에 대한 재무/뉴스 보조 코멘트 생성.

    API 키가 없거나 호출 실패 시 빈 리스트 반환.
    """
    if not API_KEY or not results:
        return []

    lines: list[str] = []
    for r in results[:max_items]:
        ticker = r.get("ticker")
        if not ticker:
            continue

        headline = _news_headline(ticker)
        income = _income_trend(ticker)

        parts = []
        if income:
            parts.append(income)
        if headline:
            parts.append(f"뉴스: {headline[:80]}")

        if parts:
            lines.append(f"- {ticker}: " + " | ".join(parts))

    return lines
