"""PriceSource interface with a working yfinance implementation and a Kite
Connect implementation. run_daily.py picks whichever is configured/available
and falls back to yfinance automatically if Kite auth isn't set up yet."""
import os
import time
from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd
import yfinance as yf

from common.utils import ROOT, get_logger, load_config

log = get_logger(__name__)


class PriceSource(ABC):
    @abstractmethod
    def get_ohlc(self, tickers: list, days: int) -> dict:
        """Returns {symbol: DataFrame[open, high, low, close, volume]} indexed by date."""

    @abstractmethod
    def get_quote(self, tickers: list) -> dict:
        """Returns {symbol: last_price} for a quick current-price check."""

    @abstractmethod
    def get_opening_range(self, tickers: list) -> dict:
        """Returns {symbol: {'open': .., 'high': .., 'low': .., 'close': .., 'volume': ..}}
        summarizing the first hour of today's trading (09:15-10:15 IST) -- used
        to score confirmed intraday momentum rather than acting purely on
        yesterday's close."""

    @abstractmethod
    def get_recent_window(self, tickers: list, minutes: int) -> dict:
        """Same shape as get_opening_range, but a rolling window of the most
        recent `minutes` of trading ending now -- not anchored to market
        open, so it's usable any time during the day (the scalp signal)."""

    @abstractmethod
    def get_last_bars(self, tickers: list, n_bars: int) -> dict:
        """Returns {symbol: [bar_dict, ...]} -- the most recent n_bars
        individual 5-minute bars, unaggregated (the momentum-shift signal)."""

    @abstractmethod
    def get_intraday_ohlc(self, tickers: list, period: str, interval: str = "5m") -> dict:
        """Returns {symbol: DataFrame[open, high, low, close, volume]} of
        unaggregated intraday bars over `period` (e.g. '1d', '5d') at
        `interval` -- the 1-Day/1-Week chart views, unlike get_ohlc (daily
        bars) or get_last_bars (only the last couple of 5-min bars)."""


class YFinancePriceSource(PriceSource):
    def __init__(self, cfg: dict = None):
        self.cfg = cfg or load_config()
        self.pcfg = self.cfg["price"]
        self.cache_dir = ROOT / self.pcfg["cache_dir"]
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def get_ohlc(self, tickers: list, days: int = None) -> dict:
        days = days or self.pcfg["history_days"]
        batch_size = self.pcfg.get("batch_size", 150)
        suffix = self.pcfg["suffix"]
        yf_tickers = [t if t.endswith(suffix) else t + suffix for t in tickers]

        result = {}
        for i in range(0, len(yf_tickers), batch_size):
            batch = yf_tickers[i : i + batch_size]
            try:
                data = yf.download(
                    batch,
                    period=f"{days}d",
                    group_by="ticker",
                    progress=False,
                    threads=True,
                    auto_adjust=True,
                )
            except Exception as e:
                log.warning("yfinance batch %d-%d failed: %s", i, i + batch_size, e)
                continue

            for yft in batch:
                symbol = yft[: -len(suffix)] if yft.endswith(suffix) else yft
                try:
                    df = data[yft] if isinstance(data.columns, pd.MultiIndex) else data
                    df = df.dropna(how="all")
                    if not df.empty:
                        result[symbol] = df.rename(columns=str.lower)
                except (KeyError, TypeError):
                    continue
            log.info("Fetched OHLC batch %d-%d (%d/%d tickers so far)", i, i + batch_size, len(result), len(tickers))

        return result

    def get_quote(self, tickers: list) -> dict:
        ohlc = self.get_ohlc(tickers, days=5)
        return {sym: float(df["close"].iloc[-1]) for sym, df in ohlc.items() if not df.empty}

    def get_opening_range(self, tickers: list) -> dict:
        import pandas as pd

        suffix = self.pcfg["suffix"]
        batch_size = self.pcfg.get("batch_size", 150)
        yf_tickers = [t if t.endswith(suffix) else t + suffix for t in tickers]

        result = {}
        for i in range(0, len(yf_tickers), batch_size):
            batch = yf_tickers[i : i + batch_size]
            try:
                data = yf.download(
                    batch, period="1d", interval="5m", group_by="ticker", progress=False, threads=True, auto_adjust=True,
                )
            except Exception as e:
                log.warning("yfinance intraday batch %d-%d failed: %s", i, i + batch_size, e)
                continue

            for yft in batch:
                symbol = yft[: -len(suffix)] if yft.endswith(suffix) else yft
                try:
                    df = data[yft] if isinstance(data.columns, pd.MultiIndex) else data
                    df = df.dropna(how="all").rename(columns=str.lower)
                    if df.empty:
                        continue
                    idx = df.index.tz_convert("Asia/Kolkata") if df.index.tz is not None else df.index.tz_localize("UTC").tz_convert("Asia/Kolkata")
                    today = idx[-1].date()
                    open_time = pd.Timestamp.combine(today, pd.Timestamp("09:15").time()).tz_localize("Asia/Kolkata")
                    cutoff_time = pd.Timestamp.combine(today, pd.Timestamp("10:15").time()).tz_localize("Asia/Kolkata")
                    mask = (idx >= open_time) & (idx <= cutoff_time)
                    window = df.loc[mask]
                    if window.empty:
                        continue
                    result[symbol] = {
                        "open": float(window["open"].iloc[0]),
                        "high": float(window["high"].max()),
                        "low": float(window["low"].min()),
                        "close": float(window["close"].iloc[-1]),
                        "volume": float(window["volume"].sum()),
                    }
                except (KeyError, TypeError, IndexError):
                    continue
            log.info("Opening-range batch %d-%d (%d/%d tickers so far)", i, i + batch_size, len(result), len(tickers))

        return result

    def get_recent_window(self, tickers: list, minutes: int = 10) -> dict:
        """Rolling window of the most recent `minutes` of today's trading,
        ending at whatever the latest available bar is -- unlike
        get_opening_range (anchored to 09:15), this works any time during
        the day, refreshing every run rather than only near market open."""
        import pandas as pd

        suffix = self.pcfg["suffix"]
        batch_size = self.pcfg.get("batch_size", 150)
        yf_tickers = [t if t.endswith(suffix) else t + suffix for t in tickers]
        n_bars = max(1, minutes // 5)

        result = {}
        for i in range(0, len(yf_tickers), batch_size):
            batch = yf_tickers[i : i + batch_size]
            try:
                data = yf.download(
                    batch, period="1d", interval="5m", group_by="ticker", progress=False, threads=True, auto_adjust=True,
                )
            except Exception as e:
                log.warning("yfinance recent-window batch %d-%d failed: %s", i, i + batch_size, e)
                continue

            for yft in batch:
                symbol = yft[: -len(suffix)] if yft.endswith(suffix) else yft
                try:
                    df = data[yft] if isinstance(data.columns, pd.MultiIndex) else data
                    df = df.dropna(how="all").rename(columns=str.lower)
                    if df.empty:
                        continue
                    window = df.tail(n_bars)
                    if window.empty:
                        continue
                    result[symbol] = {
                        "open": float(window["open"].iloc[0]),
                        "high": float(window["high"].max()),
                        "low": float(window["low"].min()),
                        "close": float(window["close"].iloc[-1]),
                        "volume": float(window["volume"].sum()),
                        "bar_count": len(window),
                    }
                except (KeyError, TypeError, IndexError):
                    continue
            log.info("Recent-window batch %d-%d (%d/%d tickers so far)", i, i + batch_size, len(result), len(tickers))

        return result

    def get_last_bars(self, tickers: list, n_bars: int = 2) -> dict:
        """Returns {symbol: [bar_dict, ...]} -- the most recent `n_bars`
        individual 5-minute bars, UNAGGREGATED (unlike get_recent_window,
        which collapses the window into one open/high/low/close). Used by
        the momentum-shift signal to compare consecutive bars against each
        other, not just look at the window as a whole."""
        import pandas as pd

        suffix = self.pcfg["suffix"]
        batch_size = self.pcfg.get("batch_size", 150)
        yf_tickers = [t if t.endswith(suffix) else t + suffix for t in tickers]

        result = {}
        for i in range(0, len(yf_tickers), batch_size):
            batch = yf_tickers[i : i + batch_size]
            try:
                data = yf.download(
                    batch, period="1d", interval="5m", group_by="ticker", progress=False, threads=True, auto_adjust=True,
                )
            except Exception as e:
                log.warning("yfinance last-bars batch %d-%d failed: %s", i, i + batch_size, e)
                continue

            for yft in batch:
                symbol = yft[: -len(suffix)] if yft.endswith(suffix) else yft
                try:
                    df = data[yft] if isinstance(data.columns, pd.MultiIndex) else data
                    df = df.dropna(how="all").rename(columns=str.lower)
                    if df.empty or len(df) < n_bars:
                        continue
                    window = df.tail(n_bars)
                    result[symbol] = [
                        {"open": float(row.open), "high": float(row.high), "low": float(row.low),
                         "close": float(row.close), "volume": float(row.volume)}
                        for row in window.itertuples()
                    ]
                except (KeyError, TypeError, IndexError):
                    continue
            log.info("Last-bars batch %d-%d (%d/%d tickers so far)", i, i + batch_size, len(result), len(tickers))

        return result

    def get_intraday_ohlc(self, tickers: list, period: str = "1d", interval: str = "5m") -> dict:
        """Full unaggregated intraday OHLCV DataFrame per ticker over
        `period` -- the 1-Day/1-Week chart views. yfinance caps 5m-interval
        history at ~60 calendar days, well beyond what '1d'/'5d' need."""
        suffix = self.pcfg["suffix"]
        batch_size = self.pcfg.get("batch_size", 150)
        yf_tickers = [t if t.endswith(suffix) else t + suffix for t in tickers]

        result = {}
        for i in range(0, len(yf_tickers), batch_size):
            batch = yf_tickers[i : i + batch_size]
            try:
                data = yf.download(
                    batch, period=period, interval=interval, group_by="ticker", progress=False, threads=True, auto_adjust=True,
                )
            except Exception as e:
                log.warning("yfinance intraday-OHLC batch %d-%d failed: %s", i, i + batch_size, e)
                continue

            for yft in batch:
                symbol = yft[: -len(suffix)] if yft.endswith(suffix) else yft
                try:
                    df = data[yft] if isinstance(data.columns, pd.MultiIndex) else data
                    df = df.dropna(how="all").rename(columns=str.lower)
                    if df.empty:
                        continue
                    # yfinance's returned tz-awareness is environment-dependent
                    # (observed UTC on Linux, already-IST on Windows) -- always
                    # normalize explicitly rather than trust whatever it handed
                    # back, same as get_opening_range above.
                    df.index = df.index.tz_convert("Asia/Kolkata") if df.index.tz is not None else df.index.tz_localize("UTC").tz_convert("Asia/Kolkata")
                    result[symbol] = df
                except (KeyError, TypeError):
                    continue

        return result


class KiteConnectPriceSource(PriceSource):
    """Requires KITE_API_KEY/SECRET and (for full automation) KITE_USER_ID/
    PASSWORD/TOTP_SECRET env vars. Raises on init if a token can't be minted --
    callers should catch this and fall back to YFinancePriceSource."""

    def __init__(self, cfg: dict = None):
        from kiteconnect import KiteConnect  # imported lazily; optional dependency
        from data.kite_auth import get_daily_access_token

        self.cfg = cfg or load_config()
        kcfg = self.cfg["kite"]
        api_key = os.environ[kcfg["api_key_env"]]
        access_token = get_daily_access_token(self.cfg)

        self.kite = KiteConnect(api_key=api_key)
        self.kite.set_access_token(access_token)
        self._instrument_map = None

    def _symbol_map(self) -> dict:
        if self._instrument_map is None:
            instruments = self.kite.instruments("NSE")
            self._instrument_map = {i["tradingsymbol"]: i["instrument_token"] for i in instruments}
        return self._instrument_map

    def get_ohlc(self, tickers: list, days: int = 120) -> dict:
        smap = self._symbol_map()
        from datetime import datetime, timedelta

        end = datetime.now()
        start = end - timedelta(days=days)
        result = {}
        for sym in tickers:
            token = smap.get(sym)
            if not token:
                continue
            try:
                candles = self.kite.historical_data(token, start, end, "day")
                df = pd.DataFrame(candles)
                if df.empty:
                    continue
                df = df.set_index("date")[["open", "high", "low", "close", "volume"]]
                result[sym] = df
                time.sleep(0.35)  # stay under Kite's rate limit
            except Exception as e:
                log.warning("Kite historical_data failed for %s: %s", sym, e)
        return result

    def get_quote(self, tickers: list) -> dict:
        instruments = [f"NSE:{t}" for t in tickers]
        quotes = {}
        batch_size = 200
        for i in range(0, len(instruments), batch_size):
            batch = instruments[i : i + batch_size]
            try:
                data = self.kite.quote(batch)
                for k, v in data.items():
                    quotes[k.split(":")[1]] = v["last_price"]
            except Exception as e:
                log.warning("Kite quote batch failed: %s", e)
        return quotes

    def get_opening_range(self, tickers: list) -> dict:
        from datetime import datetime, time as dtime

        smap = self._symbol_map()
        today = datetime.now().date()
        start = datetime.combine(today, dtime(9, 15))
        end = datetime.combine(today, dtime(10, 15))
        result = {}
        for sym in tickers:
            token = smap.get(sym)
            if not token:
                continue
            try:
                candles = self.kite.historical_data(token, start, end, "5minute")
                if not candles:
                    continue
                result[sym] = {
                    "open": float(candles[0]["open"]),
                    "high": max(c["high"] for c in candles),
                    "low": min(c["low"] for c in candles),
                    "close": float(candles[-1]["close"]),
                    "volume": float(sum(c["volume"] for c in candles)),
                }
                time.sleep(0.35)
            except Exception as e:
                log.warning("Kite opening-range fetch failed for %s: %s", sym, e)
        return result

    def get_recent_window(self, tickers: list, minutes: int = 10) -> dict:
        from datetime import datetime, timedelta

        smap = self._symbol_map()
        end = datetime.now()
        start = end - timedelta(minutes=minutes + 5)  # small buffer so we get at least one full bar
        result = {}
        for sym in tickers:
            token = smap.get(sym)
            if not token:
                continue
            try:
                candles = self.kite.historical_data(token, start, end, "5minute")
                if not candles:
                    continue
                window = candles[-max(1, minutes // 5):]
                result[sym] = {
                    "open": float(window[0]["open"]),
                    "high": max(c["high"] for c in window),
                    "low": min(c["low"] for c in window),
                    "close": float(window[-1]["close"]),
                    "volume": float(sum(c["volume"] for c in window)),
                    "bar_count": len(window),
                }
                time.sleep(0.35)
            except Exception as e:
                log.warning("Kite recent-window fetch failed for %s: %s", sym, e)
        return result

    def get_last_bars(self, tickers: list, n_bars: int = 2) -> dict:
        from datetime import datetime, timedelta

        smap = self._symbol_map()
        end = datetime.now()
        start = end - timedelta(minutes=n_bars * 5 + 5)
        result = {}
        for sym in tickers:
            token = smap.get(sym)
            if not token:
                continue
            try:
                candles = self.kite.historical_data(token, start, end, "5minute")
                if len(candles) < n_bars:
                    continue
                window = candles[-n_bars:]
                result[sym] = [
                    {"open": float(c["open"]), "high": float(c["high"]), "low": float(c["low"]),
                     "close": float(c["close"]), "volume": float(c["volume"])}
                    for c in window
                ]
                time.sleep(0.35)
            except Exception as e:
                log.warning("Kite last-bars fetch failed for %s: %s", sym, e)
        return result

    def get_intraday_ohlc(self, tickers: list, period: str = "1d", interval: str = "5m") -> dict:
        """Single-symbol lookups (the chart page's 1D/1W views), so Kite's
        bulk-fetch rate limit -- the reason kite.enabled stays off for the
        main pipeline -- doesn't apply here the way it does elsewhere."""
        from datetime import datetime, timedelta

        days_back = {"1d": 1, "5d": 5}.get(period, 5)
        kite_interval = {"5m": "5minute", "15m": "15minute", "1m": "minute"}.get(interval, "5minute")
        smap = self._symbol_map()
        end = datetime.now()
        start = end - timedelta(days=days_back + 2)  # small buffer for weekends/holidays
        result = {}
        for sym in tickers:
            token = smap.get(sym)
            if not token:
                continue
            try:
                candles = self.kite.historical_data(token, start, end, kite_interval)
                if not candles:
                    continue
                cdf = pd.DataFrame(candles).set_index("date")[["open", "high", "low", "close", "volume"]]
                result[sym] = cdf
                time.sleep(0.35)
            except Exception as e:
                log.warning("Kite intraday-OHLC fetch failed for %s: %s", sym, e)
        return result


MAX_STALE_DAYS = 4  # mirrors signals/chart_indicators.py's MAX_STALE_DAYS -- a normal Fri->Mon weekend gap is 3 calendar days, anything wider means a genuine missing bar


def patch_gaps_with_kite(daily_ohlc: dict, cfg: dict = None, today=None, lookback_days: int = 15) -> dict:
    """yfinance can have a genuine MISSING daily bar for a single stock even
    on an ordinary trading day (confirmed in practice: FEDERALBNK was
    missing one specific day's bar entirely, while every other stock's
    fetch that same day was complete -- not a market holiday, a data-source
    gap for that one ticker). Silently anchoring "prior close" on
    whatever's left produces a stale, wrong reference price.

    Rather than exclude those stocks (which would just make the list
    thinner) or switch the WHOLE bulk fetch to Kite (already tested and
    found too slow for the 15-min cadence -- see config.yaml's kite:
    comment, 30+ min for the full ~2295-ticker universe), this finds just
    the handful of stocks with a stale/missing recent bar and re-fetches
    ONLY those from Kite (exchange-sourced, not subject to yfinance's gap)
    -- small, targeted lookups, exactly what Kite's rate limit is fine for.
    Merges the patch in (Kite's rows win on any overlapping date), leaves
    everything else untouched. No-ops gracefully (returns daily_ohlc
    unchanged) if Kite isn't configured/reachable -- this is a best-effort
    enrichment, not a hard dependency."""
    today_ts = pd.Timestamp(today).normalize() if today is not None else pd.Timestamp.now().normalize()
    gappy_symbols = []
    for symbol, df in daily_ohlc.items():
        if df is None or df.empty:
            continue
        last_date = pd.Timestamp(df.index[-1]).normalize()
        check_df = df.iloc[:-1] if last_date == today_ts else df
        if check_df.empty:
            continue
        gap_days = (today_ts - pd.Timestamp(check_df.index[-1]).normalize()).days
        if gap_days > MAX_STALE_DAYS:
            gappy_symbols.append(symbol)

    if not gappy_symbols:
        return daily_ohlc

    cfg = cfg or load_config()
    try:
        kite_source = KiteConnectPriceSource(cfg)
    except Exception as e:
        log.warning("Gap-patch skipped -- Kite unavailable (%s) for %d stale symbols: %s", e, len(gappy_symbols), gappy_symbols[:10])
        return daily_ohlc

    log.info("Patching %d stale/gappy symbols from Kite: %s", len(gappy_symbols), gappy_symbols[:10])
    patch_data = kite_source.get_ohlc(gappy_symbols, days=lookback_days)
    for symbol, patch_df in patch_data.items():
        if symbol not in daily_ohlc or patch_df is None or patch_df.empty:
            continue
        combined = pd.concat([daily_ohlc[symbol], patch_df])
        combined = combined[~combined.index.duplicated(keep="last")].sort_index()
        daily_ohlc[symbol] = combined
    return daily_ohlc


def get_price_source(cfg: dict = None) -> PriceSource:
    cfg = cfg or load_config()
    if cfg.get("kite", {}).get("enabled"):
        try:
            return KiteConnectPriceSource(cfg)
        except Exception as e:
            log.warning("Kite price source unavailable (%s); falling back to yfinance", e)
    return YFinancePriceSource(cfg)


def get_buy_sell_pct(symbols: list, cfg: dict = None) -> dict:
    """Real order-book buy/sell pressure (% of pending quantity on the bid
    vs ask side) for equities, via Kite's quote() endpoint -- independent of
    kite.enabled/the main OHLC source, since quote() isn't subject to the
    per-instrument rate limit that keeps Kite out of the bulk historical
    fetch (see config.yaml's kite: comment). Works even with kite.enabled:
    false. Returns {} gracefully if Kite isn't configured at all -- this is
    an enrichment, not a required dependency.

    Returns {symbol: {'buy_pct': .., 'sell_pct': ..}}."""
    cfg = cfg or load_config()
    api_key_env = cfg.get("kite", {}).get("api_key_env", "KITE_API_KEY")
    if not os.environ.get(api_key_env):
        return {}
    try:
        from kiteconnect import KiteConnect
        from data.kite_auth import get_daily_access_token

        api_key = os.environ[api_key_env]
        token = get_daily_access_token(cfg)
        kite = KiteConnect(api_key=api_key)
        kite.set_access_token(token)
    except Exception as e:
        log.warning("Buy/sell %% enrichment unavailable (Kite not usable: %s) -- skipping, not required", e)
        return {}

    result = {}
    instruments = [f"NSE:{s}" for s in symbols]
    batch_size = 200
    for i in range(0, len(instruments), batch_size):
        batch = instruments[i : i + batch_size]
        try:
            data = kite.quote(batch)
            for k, v in data.items():
                sym = k.split(":")[1]
                buy_q, sell_q = v.get("buy_quantity", 0) or 0, v.get("sell_quantity", 0) or 0
                total = buy_q + sell_q
                if total > 0:
                    result[sym] = {"buy_pct": round(buy_q / total * 100, 1), "sell_pct": round(sell_q / total * 100, 1)}
        except Exception as e:
            log.warning("Buy/sell %% quote batch %d-%d failed: %s", i, i + batch_size, e)
    log.info("Buy/sell %% enrichment: %d/%d symbols", len(result), len(symbols))
    return result
