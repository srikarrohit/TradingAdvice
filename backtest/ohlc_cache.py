"""Incremental OHLCV cache for backtesting: each retrain only fetches days
that aren't already on disk (new trading days since last run, or an earlier
backfill if the lookback window was widened), instead of re-downloading the
full multi-year window every time. Cache lives at data_cache/backtest_ohlc/,
one CSV per symbol.

Everything here works in naive datetimes/timestamps on purpose -- daily bars
don't need tz precision, and mixing aware/naive datetimes (which is what a
CSV round-trip risks doing to a tz-aware index) is a real footgun. Strip tz
once at the boundary (_naive) rather than threading tz-awareness through
every comparison."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import timedelta

import pandas as pd
import yfinance as yf

from common.utils import ROOT, get_logger

log = get_logger(__name__)

CACHE_DIR = ROOT / "data_cache" / "backtest_ohlc"


def _naive(dt) -> pd.Timestamp:
    ts = pd.Timestamp(dt)
    return ts.tz_localize(None) if ts.tzinfo is not None else ts


def _cache_path(symbol: str):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / f"{symbol}.csv"


def _load_cached(symbol: str) -> pd.DataFrame:
    path = _cache_path(symbol)
    if not path.exists():
        return pd.DataFrame()
    try:
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        return df
    except (pd.errors.EmptyDataError, ValueError):
        return pd.DataFrame()


def _fetch_range(symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    if start >= end:
        return pd.DataFrame()
    try:
        d = yf.download(symbol + ".NS", start=start, end=end, progress=False, threads=False, auto_adjust=True)
        if d.empty:
            return pd.DataFrame()
        if isinstance(d.columns, pd.MultiIndex):
            d.columns = d.columns.get_level_values(0)
        d = d.rename(columns=str.lower)
        if d.index.tz is not None:
            d.index = d.index.tz_localize(None)
        return d
    except Exception as e:
        log.warning("Incremental fetch failed for %s (%s to %s): %s", symbol, start, end, e)
        return pd.DataFrame()


def _needed_ranges(symbol: str, start: pd.Timestamp, end: pd.Timestamp):
    """Returns (cached_df, [(fetch_start, fetch_end), ...]) -- the list is
    empty if the cache already fully covers [start, end]."""
    cached = _load_cached(symbol)
    if cached.empty:
        return cached, [(start, end)]

    needed = []
    cache_start, cache_end = cached.index.min(), cached.index.max()
    if start < cache_start:
        needed.append((start, cache_start))
    if end > cache_end + timedelta(days=1):
        needed.append((cache_end + timedelta(days=1), end))
    return cached, needed


def get_ohlc_incremental(symbols: list, start, end, max_workers: int = 8) -> dict:
    """Returns {symbol: DataFrame} covering [start, end], fetching only
    whatever's missing from each symbol's cache (new days at the end, or a
    backfill at the start if `start` predates the cache). Symbols needing a
    fetch are pulled concurrently since each is a small, independent I/O call."""
    start, end = _naive(start), _naive(end)
    cached_data, to_fetch = {}, {}
    for symbol in symbols:
        cached, needed = _needed_ranges(symbol, start, end)
        cached_data[symbol] = cached
        if needed:
            to_fetch[symbol] = needed

    fetched_pieces = {}
    if to_fetch:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {
                pool.submit(_fetch_range, symbol, r_start, r_end): symbol
                for symbol, ranges in to_fetch.items()
                for r_start, r_end in ranges
            }
            for future in as_completed(futures):
                symbol = futures[future]
                piece = future.result()
                if not piece.empty:
                    fetched_pieces.setdefault(symbol, []).append(piece)

    result = {}
    for symbol in symbols:
        pieces = ([cached_data[symbol]] if not cached_data[symbol].empty else []) + fetched_pieces.get(symbol, [])
        if not pieces:
            continue
        combined = pd.concat(pieces).sort_index()
        combined = combined[~combined.index.duplicated(keep="last")]
        combined.to_csv(_cache_path(symbol))
        mask = (combined.index >= start) & (combined.index <= end)
        result[symbol] = combined.loc[mask]

    log.info("OHLC cache: %d/%d symbols needed a new fetch (rest served entirely from cache)", len(to_fetch), len(symbols))
    return result
