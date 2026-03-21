"""데이터 수집 + 캐싱 + 시장 컨텍스트 모듈."""

import glob as _glob
import logging
import pickle
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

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
    path = _cache_path(ticker, date_str, days)
    if path.exists():
        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        except Exception:
            logger.debug("캐시 로드 실패: %s", path)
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


def cleanup_old_cache():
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


def fetch_kospi_index_ohlcv(days: int = 300) -> pd.DataFrame | None:
    """KOSPI 지수 OHLCV. pykrx 우선, 실패 시 yfinance(^KS11) 폴백."""
    cache_key = f"KOSPI_INDEX_{days}"
    if cache_key in _INDEX_CACHE:
        return _INDEX_CACHE[cache_key]

    # 1) pykrx 우선
    try:
        from pykrx import stock

        end = datetime.today()
        start = end - timedelta(days=days)
        fmt = "%Y%m%d"
        df = stock.get_index_ohlcv(start.strftime(fmt), end.strftime(fmt), "1001")
        if df is not None and not df.empty:
            _INDEX_CACHE[cache_key] = df
            return df
    except Exception as e:
        logger.info("KOSPI 지수 데이터 수집 실패(pykrx) → yfinance 폴백: %s", e)

    # 2) yfinance 폴백
    try:
        import yfinance as yf

        idx = yf.Ticker("^KS11")
        df = idx.history(period=f"{days}d")
        if df is None or df.empty:
            return None

        # 기존 로직 호환을 위해 pykrx 컬럼명 형태로 맞춤
        rename_map = {
            "Open": "시가",
            "High": "고가",
            "Low": "저가",
            "Close": "종가",
            "Volume": "거래량",
        }
        df = df.rename(columns=rename_map)
        _INDEX_CACHE[cache_key] = df
        logger.info("KOSPI 지수 데이터 yfinance 폴백 사용(^KS11)")
        return df
    except Exception as e:
        logger.warning("KOSPI 지수 데이터 수집 실패(yfinance): %s", e)
        return None


def fetch_nasdaq_index_ohlcv(days: int = 300) -> pd.DataFrame | None:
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
        logger.warning("NASDAQ 지수 데이터 수집 실패")
        return None


# ──────────────────────────────────────────────
# 종목 리스트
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


def get_kospi_stocks(dynamic: bool = False) -> list[tuple[str, str]]:
    """KOSPI 종목 리스트 반환. dynamic=True이면 pykrx 시가총액 상위 종목 시도."""
    if dynamic:
        try:
            result = fetch_kospi_top_stocks(n=100)
            if result:
                logger.info("동적 KOSPI 종목 리스트 로드 성공 (%d종목)", len(result))
                return result
        except Exception:
            logger.warning("동적 KOSPI 종목 리스트 실패, 하드코딩 폴백")
    return list(KOSPI_100)


def get_nasdaq_stocks() -> list[str]:
    """NASDAQ 종목 리스트 반환."""
    return list(NASDAQ_100)


# ──────────────────────────────────────────────
# KOSPI 데이터 수집
# ──────────────────────────────────────────────

def _fetch_naver_investor(ticker: str) -> dict[str, list]:
    """네이버 금융에서 기관/외국인 순매매량 스크래핑."""
    import re

    import requests
    from bs4 import BeautifulSoup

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
        logger.debug("네이버 투자자 데이터 수집 실패: %s", ticker)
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
        logger.debug("KOSPI OHLCV 수집 실패: %s", ticker)
        return None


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
        logger.debug("NASDAQ OHLCV 수집 실패: %s", ticker)
        return None


# ──────────────────────────────────────────────
# 배치 데이터 수집 (병렬)
# ──────────────────────────────────────────────

def fetch_kospi_ohlcv_batch(
    stocks: list[tuple[str, str]], days: int = 120, use_cache: bool = True, max_workers: int = 5
) -> dict[str, pd.DataFrame]:
    """KOSPI 종목 배치 수집 (ThreadPoolExecutor, 네이버 rate limit 고려 max_workers=5)."""
    results = {}

    def _fetch(ticker_name):
        ticker, name = ticker_name
        df = fetch_kospi_ohlcv(ticker, days=days, use_cache=use_cache)
        return ticker, df

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_fetch, s): s for s in stocks}
        for future in as_completed(futures):
            try:
                ticker, df = future.result()
                if df is not None:
                    results[ticker] = df
            except Exception:
                logger.debug("배치 수집 실패: %s", futures[future])
    return results


def fetch_nasdaq_ohlcv_batch(
    tickers: list[str], days: int = 120, use_cache: bool = True, max_workers: int = 10
) -> dict[str, pd.DataFrame]:
    """NASDAQ 종목 배치 수집 (ThreadPoolExecutor, max_workers=10)."""
    results = {}

    def _fetch(ticker):
        df = fetch_nasdaq_ohlcv(ticker, days=days, use_cache=use_cache)
        return ticker, df

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_fetch, t): t for t in tickers}
        for future in as_completed(futures):
            try:
                ticker, df = future.result()
                if df is not None:
                    results[ticker] = df
            except Exception:
                logger.debug("배치 수집 실패: %s", futures[future])
    return results


# ──────────────────────────────────────────────
# 시장 컨텍스트
# ──────────────────────────────────────────────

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
        logger.warning("VIX 조회 실패")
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
        logger.warning("지수 추세 판단 실패: %s", symbol)
        return None


def _get_kospi_trend() -> str | None:
    """KOSPI 지수 추세 판단. pykrx 실패 시 yfinance(^KS11) 폴백."""
    # 1) pykrx 우선
    try:
        from pykrx import stock

        end = datetime.today()
        start = end - timedelta(days=120)
        fmt = "%Y%m%d"
        df = stock.get_index_ohlcv(start.strftime(fmt), end.strftime(fmt), "1001")
        if df is not None and not df.empty and len(df) >= 60:
            close = df["종가"] if "종가" in df.columns else df.iloc[:, 3]
            ma20 = close.rolling(20).mean().iloc[-1]
            ma60 = close.rolling(60).mean().iloc[-1]
            return "상승" if ma20 > ma60 else "하락"
    except Exception as e:
        logger.info("KOSPI 추세 판단 실패(pykrx) → yfinance 폴백: %s", e)

    # 2) yfinance 폴백
    try:
        import yfinance as yf

        idx = yf.Ticker("^KS11")
        hist = idx.history(period="120d")
        if hist is None or len(hist) < 60:
            return None
        ma20 = hist["Close"].rolling(20).mean().iloc[-1]
        ma60 = hist["Close"].rolling(60).mean().iloc[-1]
        logger.info("KOSPI 추세 판단 yfinance 폴백 사용(^KS11)")
        return "상승" if ma20 > ma60 else "하락"
    except Exception as e:
        logger.warning("KOSPI 추세 판단 실패(yfinance): %s", e)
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

    vix = _get_vix()
    if vix is not None:
        ctx["vix"] = round(vix, 2)
        ctx["vix_cat"] = _vix_category(vix)

    if market == "KOSPI":
        ctx["trend"] = _get_kospi_trend()
    else:
        ctx["trend"] = _get_index_trend_yf("^IXIC")

    if ctx["trend"] and ctx["vix_cat"]:
        ctx["adjustment"] = MARKET_ADJUSTMENT.get(
            (ctx["trend"], ctx["vix_cat"]), 1.0
        )

    return ctx


# ──────────────────────────────────────────────
# 동적 종목 리스트 (Phase 3)
# ──────────────────────────────────────────────

def fetch_kospi_top_stocks(n: int = 100) -> list[tuple[str, str]] | None:
    """pykrx 시가총액 상위 N종목 동적 로드. 실패 시 None 반환."""
    try:
        from pykrx import stock
        date_str = datetime.today().strftime("%Y%m%d")
        df = stock.get_market_cap(date_str, market="KOSPI")
        if df.empty:
            return None
        df = df.sort_values("시가총액", ascending=False).head(n)
        result = []
        for ticker in df.index:
            name = stock.get_market_ticker_name(ticker)
            result.append((ticker, name or ticker))
        return result
    except Exception:
        logger.warning("동적 KOSPI 종목 리스트 수집 실패")
        return None
