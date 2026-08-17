"""Walk-forward backtest of breakout_confirmation_signal on real historical
5-min bars -- answers the question the formula docstrings kept flagging as
open ("illustrative, not backtested"): does this signal actually make money,
and are its thresholds (RVOL bands, ADX>=20, ATR stop floor, 1.5x R target)
reasonable?

Strictly no lookahead: at simulated bar i of a session, only bars [0..i] of
that session and full prior sessions are visible -- exactly what
signals/chart_indicators.py's live callers see bar-by-bar during the day.
yfinance caps 5-min history at ~60 calendar days, so that's the whole
backtest window; short by professional standards, but real, not fabricated.

Usage: python -m backtest.intraday_backtest [--universe-limit 40] [--all-stocks]
Writes backtest/breakout_trades.csv (one row per simulated trade) and prints
a report (trade count, win rate, avg R, profit factor, expectancy) broken
down by verdict (STRONG BUY vs REVERSAL BUY (high risk)).
"""
import argparse
from datetime import timedelta

import numpy as np
import pandas as pd
import yfinance as yf

from common.utils import ROOT, get_logger, load_config
from data.nse_universe import fetch_universe
from data.price_fetch import get_price_source
from signals.chart_indicators import (
    breakout_confirmation_signal,
    compute_chart_payload,
    _daily_trend_bullish,
)

log = get_logger(__name__)

LOOKBACK_DAYS = 20   # matches compute_time_of_day_rvol's default
WARMUP_DAYS = 20     # sessions reserved for the RVOL baseline before simulating trades
MIN_BARS = 15        # matches score_universe_*'s min_bars liquidity/history gate


def _select_liquid_universe(cfg: dict, limit: int) -> list:
    """Same top-by-dollar-volume approach as backtest/backtest.py's swing
    backtest, restricted to the same min/max price band the live intraday
    pipeline uses -- so the backtest universe actually resembles what
    run_daily.py evaluates every day, not an arbitrary sample."""
    scfg = cfg["scoring"]
    universe = fetch_universe(cfg)
    candidates = universe["symbol"].head(400).tolist()
    probe = yf.download(
        [s + ".NS" for s in candidates], period="30d", group_by="ticker", progress=False, threads=True, auto_adjust=True,
    )
    liquidity = {}
    for sym in candidates:
        yft = sym + ".NS"
        try:
            d = probe[yft] if isinstance(probe.columns, pd.MultiIndex) else probe
            d = d.dropna(how="all")
            if d.empty:
                continue
            last_close = float(d["Close"].iloc[-1])
            if last_close < scfg["min_price"] or last_close > scfg.get("max_price", 1e9):
                continue
            liquidity[sym] = float((d["Close"] * d["Volume"]).tail(20).mean())
        except Exception:
            continue
    return sorted(liquidity, key=liquidity.get, reverse=True)[:limit]


def _all_universe_symbols(cfg: dict) -> list:
    """Every symbol NSE lists (no top-400 liquidity pre-filter, no
    dollar-volume ranking/cutoff) -- for an --all-stocks run. Price-band
    filtering (scoring.min_price/max_price) still happens, but inline in
    the main loop using the daily bars already being fetched for the trend
    veto, instead of a separate throwaway 30-day probe fetch per symbol."""
    return fetch_universe(cfg)["symbol"].tolist()


def _slot_rvol_baseline(prior_bars: pd.DataFrame) -> pd.Series:
    """Mean volume per HH:MM time-of-day slot over `prior_bars` (sessions
    strictly before the day being simulated) -- the same math as
    compute_time_of_day_rvol, precomputed once per simulated day instead of
    re-filtering the full multi-month frame on every single bar (that
    per-bar reslice is fine for a live one-off chart-page lookup but far too
    slow multiplied over tens of thousands of backtest bars)."""
    if prior_bars.empty:
        return pd.Series(dtype=float)
    slots = prior_bars.index.strftime("%H:%M")
    return prior_bars.groupby(slots)["volume"].mean()


def run_intraday_backtest(cfg: dict = None, universe_limit: int = 40, all_stocks: bool = False) -> dict:
    cfg = cfg or load_config()
    scfg = cfg["scoring"]
    if all_stocks:
        symbols = _all_universe_symbols(cfg)
        log.info("Running the FULL NSE universe (no liquidity pre-filter): %d symbols", len(symbols))
    else:
        log.info("Selecting top %d liquid tickers for intraday breakout backtest", universe_limit)
        symbols = _select_liquid_universe(cfg, universe_limit)
        log.info("Universe: %s", symbols)

    price_source = get_price_source()
    log.info("Fetching 60d of 5-min bars for %d tickers (yfinance's max for this interval)", len(symbols))
    bars_by_symbol = price_source.get_intraday_ohlc(symbols, period="60d", interval="5m")
    log.info("Fetching daily bars (SMA50 + 10-session-return trend veto) for %d tickers", len(symbols))
    daily_by_symbol = price_source.get_ohlc(symbols, days=400)

    trades = []
    n_price_filtered = 0
    for symbol, full_df in bars_by_symbol.items():
        full_df = full_df.dropna(how="all")
        if full_df.empty:
            continue
        daily_df = daily_by_symbol.get(symbol)
        if all_stocks:
            # No liquidity ranking in this mode, so still apply the app's
            # own price band (config.yaml scoring.min_price/max_price) --
            # same filter the live pipeline applies, just done inline here
            # instead of via a separate probe fetch.
            if daily_df is None or daily_df.empty:
                continue
            last_close = float(daily_df["close"].iloc[-1])
            if last_close < scfg["min_price"] or last_close > scfg.get("max_price", 1e9):
                n_price_filtered += 1
                continue
        dates = sorted(full_df.index.normalize().unique())
        if len(dates) <= WARMUP_DAYS:
            continue

        for day in dates[WARMUP_DAYS:]:
            day_mask = full_df.index.normalize() == day
            day_df = full_df[day_mask]
            if len(day_df) < MIN_BARS:
                continue

            prior_mask = (full_df.index.normalize() < day) & (full_df.index.normalize() >= day - timedelta(days=LOOKBACK_DAYS * 3))
            # *3 calendar-day pad for weekends/holidays -- trimmed to the
            # most recent LOOKBACK_DAYS actual sessions right below.
            prior_bars = full_df[prior_mask]
            prior_dates = sorted(prior_bars.index.normalize().unique())[-LOOKBACK_DAYS:]
            prior_bars = prior_bars[prior_bars.index.normalize().isin(prior_dates)]
            if prior_bars.empty:
                continue
            slot_baseline = _slot_rvol_baseline(prior_bars)

            daily_trend = None
            daily_highs = None
            if daily_df is not None and not daily_df.empty:
                # full_df (intraday) is tz-aware (Asia/Kolkata); daily_df's
                # index is tz-naive -- strip tz before comparing.
                day_naive = day.tz_localize(None) if day.tzinfo is not None else day
                daily_idx = daily_df.index.tz_localize(None) if daily_df.index.tz is not None else daily_df.index
                daily_history = daily_df[daily_idx.normalize() < day_naive]
                daily_trend = _daily_trend_bullish(daily_history)
                daily_highs = daily_history["high"].tolist() if not daily_history.empty else None

            # Compute the WHOLE day's indicator series once instead of
            # recomputing them from scratch on every single bar (the
            # original per-bar `compute_chart_payload(day_df.iloc[:i+1])`
            # made this O(bars^2) per day). Every indicator here (SMA/EMA
            # rolling windows, Wilder smoothing, VWAP cumsum) is strictly
            # backward-looking, so the value AT position i computed from the
            # full day is bit-identical to computing it on a slice ending at
            # i -- this is a pure performance fix, not an approximation.
            # Slicing the precomputed lists per-bar below reproduces exactly
            # what the old per-bar recomputation returned.
            full_day_payload = compute_chart_payload(day_df)

            for i in range(MIN_BARS - 1, len(day_df)):
                slot = day_df.index[i].strftime("%H:%M")
                baseline = slot_baseline.get(slot)
                rvol = (float(day_df["volume"].iloc[i]) / baseline) if baseline and baseline > 0 else None

                payload = {k: v[: i + 1] for k, v in full_day_payload.items()}
                b = breakout_confirmation_signal(payload, daily_trend_bullish=daily_trend, rvol_tod=rvol, daily_highs=daily_highs)
                if not b or b["verdict"] not in ("STRONG BUY", "REVERSAL BUY (high risk)"):
                    continue

                entry, target, stop = b["entry"], b["target"], b["stop"]
                if not (entry and target and stop) or stop >= entry:
                    continue

                exit_price, exit_reason, exit_ts = None, "eod_close", day_df.index[-1]
                for j in range(i + 1, len(day_df)):
                    lo, hi = float(day_df["low"].iloc[j]), float(day_df["high"].iloc[j])
                    hit_stop, hit_target = lo <= stop, hi >= target
                    if hit_stop and hit_target:
                        # Ambiguous which came first inside one 5-min bar --
                        # assume the worse outcome (stop) rather than flatter
                        # the strategy's own results.
                        exit_price, exit_reason, exit_ts = stop, "stop", day_df.index[j]
                        break
                    if hit_stop:
                        exit_price, exit_reason, exit_ts = stop, "stop", day_df.index[j]
                        break
                    if hit_target:
                        exit_price, exit_reason, exit_ts = target, "target", day_df.index[j]
                        break
                if exit_price is None:
                    exit_price = float(day_df["close"].iloc[-1])

                risk = entry - stop
                trades.append({
                    "symbol": symbol, "day": str(day.date()), "entry_time": day_df.index[i],
                    "exit_time": exit_ts, "verdict": b["verdict"], "signal_version": b.get("signal_version", "unknown"),
                    "entry": entry, "target": target, "stop": stop,
                    "exit_price": exit_price, "exit_reason": exit_reason,
                    "r_multiple": (exit_price - entry) / risk if risk > 0 else 0.0,
                    "pnl_pct": exit_price / entry - 1,
                })
                break  # one trade per symbol per day -- no pyramiding into the same setup

    if all_stocks:
        log.info("Price-band filtered out %d symbols (outside min_price/max_price)", n_price_filtered)
    new_trades_df = pd.DataFrame(trades)
    out_path = ROOT / "backtest" / "breakout_trades.csv"

    # Accumulate across runs instead of overwriting -- the whole point of
    # the weekly cron is to grow the sample toward the hundreds/thousands
    # of trades needed to trust an edge this small, and yfinance's rolling
    # 60-day window means each week's run naturally covers mostly-new days.
    # Dedup on (symbol, day, entry_time): the same signal re-appearing
    # because two runs' 60-day windows overlapped shouldn't be double-counted.
    if out_path.exists():
        existing_df = pd.read_csv(out_path, parse_dates=["entry_time", "exit_time"])
        if "signal_version" not in existing_df.columns:
            # Trades written before this column existed -- label them
            # explicitly rather than leaving them NaN, so segmenting by
            # version in the report doesn't silently drop them.
            existing_df["signal_version"] = "v1-7check"
        combined = pd.concat([existing_df, new_trades_df], ignore_index=True)
        combined = combined.drop_duplicates(subset=["symbol", "day", "entry_time"], keep="last")
    else:
        combined = new_trades_df
    combined = combined.sort_values(["day", "entry_time"]).reset_index(drop=True)
    combined.to_csv(out_path, index=False)
    log.info("Wrote %d simulated trades (%d new this run) to %s", len(combined), len(new_trades_df), out_path)

    return {"trades_df": combined, "report": _build_report(combined)}


# Round-trip cost estimate for an NSE intraday trade via a discount broker:
# brokerage (~flat, negligible in %% terms at reasonable size) + STT (0.025%%
# sell side) + exchange/SEBI charges + GST + stamp duty (small, fractions of
# a bp combined) + realistic slippage on a 5-min-bar strategy (orders don't
# fill at the exact printed close). 0.15%% of trade value, round trip, is a
# reasonable working estimate -- NOT a precise brokerage calculator, and
# deliberately not tuned to flatter the result either way.
ROUND_TRIP_COST_PCT = 0.15


def _bucket_stats(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"trades": 0}

    # Cost-adjusted R: the cost is a %% of trade value (both legs combined),
    # so convert it into the same risk-per-share units as r_multiple before
    # subtracting -- a trade with a tight stop (small risk-per-share) eats a
    # proportionally bigger cost in R-terms than one with a wide stop.
    risk_per_share = (df["entry"] - df["stop"]).replace(0, pd.NA)
    cost_in_r = (ROUND_TRIP_COST_PCT / 100 * df["entry"]) / risk_per_share
    net_r = df["r_multiple"] - cost_in_r.fillna(0)

    wins = df[df["r_multiple"] > 0]
    losses = df[df["r_multiple"] <= 0]
    gross_win = wins["r_multiple"].sum()
    gross_loss = -losses["r_multiple"].sum()

    net_wins = net_r[net_r > 0]
    net_losses = net_r[net_r <= 0]
    net_gross_win = net_wins.sum()
    net_gross_loss = -net_losses.sum()

    return {
        "trades": int(len(df)),
        "win_rate": round(float((df["r_multiple"] > 0).mean()), 3),
        "avg_r_multiple": round(float(df["r_multiple"].mean()), 3),
        "profit_factor": round(float(gross_win / gross_loss), 3) if gross_loss > 0 else (float("inf") if gross_win > 0 else 0.0),
        "expectancy_r": round(float(df["r_multiple"].mean()), 3),
        "avg_pnl_pct": round(float(df["pnl_pct"].mean()) * 100, 2),
        "target_hit_pct": round(float((df["exit_reason"] == "target").mean()), 3),
        "stop_hit_pct": round(float((df["exit_reason"] == "stop").mean()), 3),
        "eod_close_pct": round(float((df["exit_reason"] == "eod_close").mean()), 3),
        # Net of ROUND_TRIP_COST_PCT -- what the review specifically asked for:
        # does the edge survive realistic brokerage/STT/slippage, not just the
        # frictionless gross simulation above.
        "net_win_rate": round(float((net_r > 0).mean()), 3),
        "net_avg_r_multiple": round(float(net_r.mean()), 3),
        "net_profit_factor": round(float(net_gross_win / net_gross_loss), 3) if net_gross_loss > 0 else (float("inf") if net_gross_win > 0 else 0.0),
        "net_expectancy_r": round(float(net_r.mean()), 3),
    }


def _entry_time_breakdown(trades_df: pd.DataFrame, freq_minutes: int = 30) -> list:
    """Win rate/avg R by entry time-of-day (IST), bucketed every
    `freq_minutes` -- the backtest's own first real finding was that entries
    later in the session outperformed late-morning ones (see
    breakout_confirmation_signal's docstring). 30-min buckets (not 1-hour)
    give a finer read once the sample is big enough to support it, without
    hard-coding any cutoff into the actual trading logic -- this is
    measurement, not a rule."""
    if trades_df.empty or "entry_time" not in trades_df.columns:
        return []
    # utc=True first: after concatenating freshly-computed Timestamps with
    # ones re-parsed from CSV, the column can end up as mixed-representation
    # objects that plain to_datetime() can't infer consistently.
    times = pd.to_datetime(trades_df["entry_time"], utc=True).dt.tz_convert("Asia/Kolkata")
    minutes_since_midnight = times.dt.hour * 60 + times.dt.minute
    bucket_start = (minutes_since_midnight // freq_minutes) * freq_minutes
    rows = []
    for start, group in trades_df.groupby(bucket_start):
        end = start + freq_minutes
        rows.append({
            "window": f"{int(start // 60):02d}:{int(start % 60):02d}-{int(end // 60):02d}:{int(end % 60):02d}",
            "trades": int(len(group)),
            "avg_r_multiple": round(float(group["r_multiple"].mean()), 3),
            "win_rate": round(float((group["r_multiple"] > 0).mean()), 3),
        })
    return sorted(rows, key=lambda r: r["window"])


def _build_report(trades_df: pd.DataFrame) -> dict:
    if trades_df.empty:
        return {"error": "No trades simulated -- either the universe never fired STRONG BUY/REVERSAL BUY in the backtest window, or data fetch failed. Check logs above."}
    report = {"overall": _bucket_stats(trades_df)}
    for verdict, group in trades_df.groupby("verdict"):
        report[verdict] = _bucket_stats(group)
    # Segmented by signal_version too -- the check set changes over time
    # (e.g. v1-7check -> v2-min-rr added check #8), so mixing results from
    # two different rulesets into one number would be misleading.
    report["by_signal_version"] = {}
    if "signal_version" in trades_df.columns:
        for version, group in trades_df.groupby("signal_version"):
            report["by_signal_version"][version] = _bucket_stats(group)
    report["overall"]["by_entry_time"] = _entry_time_breakdown(trades_df)
    report["round_trip_cost_pct_assumed"] = ROUND_TRIP_COST_PCT
    log.info("Intraday breakout backtest report: %s", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe-limit", type=int, default=40)
    parser.add_argument("--all-stocks", action="store_true", help="Run the full NSE universe (no liquidity ranking/cutoff) instead of the top --universe-limit liquid names.")
    args = parser.parse_args()
    result = run_intraday_backtest(universe_limit=args.universe_limit, all_stocks=args.all_stocks)
    print(result["report"])
