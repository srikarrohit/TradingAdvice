#!/usr/bin/env python3
"""Lightweight, market-open-ready companion to run_daily.py's Range
Trading feature: the 5-year FEASIBILITY + confidence read
(swing_day_assessment) only needs daily OHLC history, which is available
at ANY time of day -- unlike the live "BUY near support" trigger itself
(range_trading_signal, which needs ADX(14) on today's own intraday bars,
a real ~70-minute-after-open technical floor, see run_daily.py's own
WINDOW_START reasoning), there's no reason the feasibility screen has to
wait for intraday bars to accumulate.

Runs the whole trading day (09:15-15:30 IST), on the same ~15-min cron
cadence as the main pipeline, so the feasibility list is continuously kept
fresh -- if some stock's own 5-year history crosses the 60% bar (a daily
close moving its trailing range% average, however gradually), this picks
it up on the next cycle rather than only once at market open. Genuinely
overlaps with score_universe_range_trading's own built-in feasibility
gate once the main pipeline is running (10:15 onward) -- that duplication
is deliberate and harmless (this is a cheap daily-bar-only computation),
it just means this list stays available and independently checked all
day, not only in the pre-10:15 gap before the main pipeline can compute
its own live intraday trigger. Before 10:15, this is the ONLY source for
a "stocks worth watching for range trading today" list. The predicted
band is re-anchored on a CURRENT live quote each cycle (falling back to
yesterday's close if a quote isn't available, e.g. right at market open
when they're nearly identical anyway) -- see the quote-fetch below -- so
the prediction reflects whatever's already happened in today's own
session, not a fixed pre-market guess that never gets revisited."""
import sys
from datetime import datetime, time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # archive/ moved out of repo root -- see archive/README.md

from common.utils import ROOT, get_logger, load_config
from data.price_fetch import get_price_source, patch_gaps_with_kite
from data.nse_universe import fetch_universe
from signals.chart_indicators import _daily_trend_bullish, _last_completed_daily_df, swing_day_assessment
from signals.technical import score_all as score_technical

log = get_logger("run_range_feasibility")
IST = ZoneInfo("Asia/Kolkata")
WINDOW_START = dtime(9, 15)   # market open
WINDOW_END = dtime(15, 30)    # NSE close -- runs the whole day, kept fresh continuously (see module docstring)
MIN_RANGE_DAY_FREQUENCY_PCT = 75.0  # same feasibility bar as score_universe_range_trading
MIN_CONFIDENCE_PCT = 75.0  # same safer-margin confidence bar as score_universe_range_trading -- lowered from 90% once the ACF-sweep formula spread scoring across more factors, making 90% nearly unreachable (max observed across all feasible+trending stocks was 84.3%)
MIN_PREDICTION_ACCURACY_PCT = 70.0  # same accuracy-diagnostic bar as score_universe_range_trading -- % of out-of-sample days this stock's swing estimate landed within 0.5x-1.5x the actual realized range% (universe median ~78.5%, global 77.1%)
RANGE_TRADING_HISTORY_DAYS = 1900  # ~5.2 calendar years -> ~1300 trading days -- swing_day_assessment's lookback_years=5 default needs a REAL 5 years, cfg["price"]["history_days"] (260, tuned for SMA200) silently capped this to ~1yr before
STOP_BUFFER_PCT = 0.5  # extra cushion below expected_low for the stop -- expected_low itself is already the backtested swing-estimate boundary, not a hard floor; a stop placed exactly AT it would trigger on ordinary noise around the boundary


def within_window(now_ist: datetime = None) -> bool:
    now_ist = now_ist or datetime.now(IST)
    if now_ist.weekday() >= 5:
        return False
    return WINDOW_START <= now_ist.time() < WINDOW_END


def main():
    now_ist = datetime.now(IST)
    force = "--force" in sys.argv
    if not within_window(now_ist) and not force:
        log.info("Outside trading hours (%s IST) -- skipping. (--force to override)", now_ist.strftime("%H:%M"))
        return

    cfg = load_config()
    price_source = get_price_source()
    universe = fetch_universe(cfg)
    symbols = universe["symbol"].tolist()
    log.info("Fetching ~5yr daily bars for %d NSE-listed equities", len(symbols))
    # A single deeper fetch (RANGE_TRADING_HISTORY_DAYS, not the shallower
    # cfg history_days) serves BOTH the liquidity/technical screen below
    # (its SMA200 etc. are trailing windows off the tail -- more prior
    # history doesn't change their meaning) AND swing_day_assessment's real
    # 5-year lookback, rather than fetching the whole universe twice.
    daily_ohlc = price_source.get_ohlc(symbols, days=RANGE_TRADING_HISTORY_DAYS)
    # yfinance can have a genuine missing bar for a single stock even on an
    # ordinary trading day (confirmed: FEDERALBNK) -- patch just the
    # handful of affected symbols from Kite rather than anchoring
    # "prior close" on stale data. No-ops if Kite isn't configured.
    daily_ohlc = patch_gaps_with_kite(daily_ohlc, cfg, today=now_ist.date())
    technical = score_technical(daily_ohlc, cfg["scoring"]["min_price"], cfg["scoring"]["min_avg_volume"])

    liquid_count = 0
    rows = []
    for symbol, t in technical.items():
        if not t.get("is_liquid"):
            continue
        liquid_count += 1
        daily_df = daily_ohlc.get(symbol)
        if daily_df is None or daily_df.empty:
            continue
        swing = swing_day_assessment(daily_df, today=now_ist.date(), symbol=symbol)
        if not swing or swing["range_day_frequency_pct"] < MIN_RANGE_DAY_FREQUENCY_PCT:
            continue
        # Trend gate (same as score_universe_range_trading): feasibility is
        # purely about range-WIDTH, not direction -- reuse the same
        # SMA50/no-sharp-decline check breakout signals already veto on,
        # "rising on the whole," not a day-by-day requirement.
        if _daily_trend_bullish(daily_df) is False:
            continue
        # Confidence gate (same as score_universe_range_trading): a safer
        # margin than feasibility/trend alone give.
        if swing["range_trading_confidence_pct"] < MIN_CONFIDENCE_PCT:
            continue
        # Prediction-accuracy gate (same as score_universe_range_trading):
        # EXCLUDED on a data gap, not kept -- by explicit request, only
        # stocks with a PROVEN >=80% out-of-sample hit rate belong here.
        accuracy = swing.get("prediction_accuracy_pct")
        if accuracy is None or accuracy < MIN_PREDICTION_ACCURACY_PCT:
            continue
        # Use the last COMPLETED day, not the raw fetch's last row -- during
        # market hours that row can be today's own still-forming session
        # (see _last_completed_daily_df), and mislabeling today's own live
        # price as "prior close" is exactly wrong for a placeholder meant
        # to stand in for yesterday's finished close.
        completed_df = _last_completed_daily_df(daily_df, now_ist.date())
        if completed_df is None or completed_df.empty:
            continue
        last_row = completed_df.iloc[-1]
        prior_close = float(last_row["close"])
        rows.append({
            "symbol": symbol,
            "range_day_frequency_pct": swing["range_day_frequency_pct"],
            "range_trading_confidence_pct": swing["range_trading_confidence_pct"],
            "prediction_accuracy_pct": accuracy,
            "expected_range_pct": swing["expected_range_pct"],
            "trend_1mo_pct": swing.get("trend_1mo_pct"),
            "swing_day_label": swing["label"],
            "prior_close": round(prior_close, 2),
            "prior_day_high": round(float(last_row["high"]), 2),
            "prior_day_low": round(float(last_row["low"]), 2),
        })

    # Re-anchor on the CURRENT live price, not yesterday's close, once the
    # day is underway -- by explicit request/observation: a band computed
    # once before market open and never revisited stays blind to
    # everything that's already happened today (confirmed wrong in
    # practice: LT dropped from a 4064 prior close toward 4034 intraday,
    # and a band still centered on 4064 kept predicting a target near its
    # own recent high that price was no longer realistically near). Near
    # market open this barely changes anything (current price ~= prior
    # close); later in the day it reflects the session's own story. The
    # backtested WIDTH (expected_range_pct) is unchanged -- only the
    # center moves. Falls back to prior_close if a live quote isn't
    # available for a symbol.
    if rows:
        quotes = price_source.get_quote([r["symbol"] for r in rows])
        for r in rows:
            anchor = quotes.get(r["symbol"]) or r["prior_close"]
            half_range = anchor * r["expected_range_pct"] / 200
            expected_low = round(anchor - half_range, 2)
            expected_high = round(anchor + half_range, 2)
            # The prediction band itself IS the trade plan: buy near the
            # predicted LOW (this stock's own backtested, proven-accurate
            # support from HERE), target the predicted HIGH, stop a small
            # buffer below the predicted low -- since expected_low is the
            # estimate's own boundary, not a hard floor, a stop placed
            # exactly AT it would trigger on ordinary noise.
            r.update({
                "current_price": round(anchor, 2),
                "expected_low": expected_low,
                "expected_high": expected_high,
                "buy_price": expected_low,
                "target": expected_high,
                "stop": round(expected_low * (1 - STOP_BUFFER_PCT / 100), 2),
            })

    # Grouped sort: today's confidence descending, then feasibility
    # descending, then current price ascending.
    df = pd.DataFrame(rows).sort_values(
        ["range_trading_confidence_pct", "range_day_frequency_pct", "current_price"],
        ascending=[False, False, True],
    ).reset_index(drop=True) if rows else pd.DataFrame()
    log.info("Range feasibility (market-open list): %d/%d liquid stocks clear the %.0f%% bar", len(df), liquid_count, MIN_RANGE_DAY_FREQUENCY_PCT)

    if not df.empty:
        out_dir = ROOT / "output"
        out_dir.mkdir(exist_ok=True)
        today_str = now_ist.strftime("%Y-%m-%d")
        df.to_csv(out_dir / f"{today_str}_range_feasibility.csv", index=False)


if __name__ == "__main__":
    main()
