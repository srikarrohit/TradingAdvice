"""One-off research script: does previous-day technical setup actually predict
which stocks have the strongest first-hour (09:15-10:15) move the next
trading day? Answers this honestly with real historical data before trusting
(or building further on) the pre-market outlook page.

Limited to yfinance's ~60-day intraday retention window -- can't validate
further back than that with free data.
"""
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import spearmanr

from backtest.ohlc_cache import get_ohlc_incremental
from common.utils import get_logger, load_config
from data.nse_universe import fetch_universe

log = get_logger(__name__)


def run_validation(n_tickers: int = 150, top_n: int = 20):
    cfg = load_config()
    universe = fetch_universe(cfg)

    log.info("Selecting %d liquid tickers via quick probe", n_tickers)
    probe_symbols = universe["symbol"].head(400).tolist()
    probe = yf.download([s + ".NS" for s in probe_symbols], period="30d", group_by="ticker", progress=False, threads=True, auto_adjust=True)
    liquidity = {}
    for sym in probe_symbols:
        yft = sym + ".NS"
        try:
            d = probe[yft] if len(probe_symbols) > 1 else probe
            liquidity[sym] = float((d["Close"] * d["Volume"]).tail(20).mean())
        except Exception:
            continue
    top_symbols = sorted(liquidity, key=liquidity.get, reverse=True)[:n_tickers]

    from datetime import datetime, timedelta, timezone
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=90)
    log.info("Fetching daily OHLC (for technical scores) for %d tickers", len(top_symbols))
    daily_ohlc = get_ohlc_incremental(top_symbols, start, end)

    log.info("Fetching 60d intraday 5m bars for %d tickers (this covers the first-hour actuals)", len(top_symbols))
    intraday_by_symbol = {}
    batch_size = 100
    for i in range(0, len(top_symbols), batch_size):
        batch = [s + ".NS" for s in top_symbols[i : i + batch_size]]
        try:
            data = yf.download(batch, period="60d", interval="5m", group_by="ticker", progress=False, threads=True, auto_adjust=True)
        except Exception as e:
            log.warning("Intraday batch fetch failed: %s", e)
            continue
        for yft in batch:
            sym = yft[:-3]
            try:
                d = data[yft] if len(batch) > 1 else data
                d = d.dropna(how="all").rename(columns=str.lower)
                if d.empty:
                    continue
                idx = d.index.tz_convert("Asia/Kolkata") if d.index.tz is not None else d.index.tz_localize("UTC").tz_convert("Asia/Kolkata")
                d.index = idx
                intraday_by_symbol[sym] = d
            except (KeyError, TypeError):
                continue
        log.info("Intraday fetch progress: %d/%d tickers", min(i + batch_size, len(top_symbols)), len(top_symbols))

    log.info("Computing prev-day technical score -> next-day first-hour return pairs")
    from signals.technical import score_ticker

    rows = []
    for sym in top_symbols:
        if sym not in daily_ohlc or sym not in intraday_by_symbol:
            continue
        daily = daily_ohlc[sym].dropna(how="all")
        if len(daily) < 30:
            continue
        intraday = intraday_by_symbol[sym]
        intraday_days = sorted(set(intraday.index.date))

        for day in intraday_days:
            prev_days = daily.index[daily.index.date < day]
            if len(prev_days) < 25:
                continue
            hist = daily.loc[daily.index <= prev_days[-1]]
            tech = score_ticker(hist, cfg["scoring"]["min_price"], cfg["scoring"]["min_avg_volume"])
            if not tech:
                continue

            day_bars = intraday[(intraday.index.date == day)]
            open_time = pd.Timestamp.combine(day, pd.Timestamp("09:15").time()).tz_localize("Asia/Kolkata")
            cutoff_time = pd.Timestamp.combine(day, pd.Timestamp("10:15").time()).tz_localize("Asia/Kolkata")
            window = day_bars[(day_bars.index >= open_time) & (day_bars.index <= cutoff_time)]
            if window.empty:
                continue
            first_hour_return = float(window["close"].iloc[-1] / window["open"].iloc[0] - 1)

            rows.append({
                "date": day, "symbol": sym,
                "prev_technical_score": tech["technical_score"],
                "prev_mom_5d": tech["mom_5d"], "prev_rsi": tech["rsi"],
                "first_hour_return": first_hour_return,
            })

    df = pd.DataFrame(rows)
    log.info("Built %d (day, symbol) pairs across %d trading days", len(df), df["date"].nunique())

    if df.empty:
        print("No data -- validation inconclusive.")
        return

    overall_corr, overall_p = spearmanr(df["prev_technical_score"], df["first_hour_return"])
    print(f"\nOverall rank correlation (prev-day technical_score vs next first-hour return): {overall_corr:.4f} (p={overall_p:.4f}, n={len(df)})")

    hit_rates = []
    for day, group in df.groupby("date"):
        if len(group) < top_n:
            continue
        predicted_top = set(group.sort_values("prev_technical_score", ascending=False).head(top_n)["symbol"])
        actual_top = set(group.sort_values("first_hour_return", ascending=False).head(top_n)["symbol"])
        overlap = len(predicted_top & actual_top)
        hit_rates.append(overlap / top_n)

    if hit_rates:
        random_baseline = top_n / df.groupby("date").size().mean()
        print(f"Avg overlap between predicted top-{top_n} and actual top-{top_n} movers: {np.mean(hit_rates)*100:.1f}%")
        print(f"Random-chance baseline overlap: {random_baseline*100:.1f}%")
        print(f"Days evaluated: {len(hit_rates)}")

    return df


if __name__ == "__main__":
    run_validation()
