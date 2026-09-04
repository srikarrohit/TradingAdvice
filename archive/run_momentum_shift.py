#!/usr/bin/env python3
"""Standalone momentum-shift orchestrator, decoupled from run_daily.py's
10:15 AM gate -- this signal only needs two consecutive 5-min bars (available
from ~9:25 AM), not a confirmed first hour, so it starts at market open and
is meant to be cron'd every 5 minutes throughout the session.

The technical baseline (is_liquid, volume_ratio) it filters against is a
slow-moving, once-a-day fetch (~2080 tickers of daily OHLC, minutes to
build) -- refetching that every 5 minutes would blow the cadence for no
benefit, so it's built once per day and cached; only the last-2-bars fetch
(fast, bulk, no rate limit) runs on every 5-minute firing."""
import os
import sys
import time
from datetime import datetime, time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # archive/ moved out of repo root -- see archive/README.md

from common.technical_baseline import get_or_build_technical_baseline
from common.utils import ROOT, get_logger, load_config
from data.price_fetch import get_price_source
from signals.momentum_shift import build_momentum_shift_rankings, market_volume_pulse

log = get_logger("run_momentum_shift")

IST = ZoneInfo("Asia/Kolkata")
WINDOW_START = dtime(9, 20)   # ~5 min after open, enough for 2 completed 5-min bars
WINDOW_END = dtime(15, 30)


def within_trading_window(now_ist: datetime = None) -> bool:
    now_ist = now_ist or datetime.now(IST)
    if now_ist.weekday() >= 5:
        return False
    return WINDOW_START <= now_ist.time() <= WINDOW_END


def main():
    started = time.time()
    now_ist = datetime.now(IST)
    force = "--force" in sys.argv or os.environ.get("FORCE_RUN") == "1"
    if not within_trading_window(now_ist) and not force:
        log.info("Outside momentum-shift window (%s IST) -- skipping. (--force to override)", now_ist.strftime("%H:%M"))
        return

    cfg = load_config()
    shift_cfg = cfg.get("momentum_shift", {})
    if not shift_cfg.get("enabled", True):
        log.info("momentum_shift disabled in config -- skipping.")
        return

    log.info("=== Momentum-shift run starting: %s IST ===", now_ist.strftime("%Y-%m-%d %H:%M:%S"))
    today_str = now_ist.strftime("%Y-%m-%d")
    technical = get_or_build_technical_baseline(cfg, today_str)

    price_source = get_price_source(cfg)
    log.info("Fetching last 2 bars for %d tickers", len(technical))
    last_bars = price_source.get_last_bars(list(technical.keys()), n_bars=2)
    shift_rankings = build_momentum_shift_rankings(last_bars, technical, cfg)
    log.info("Momentum shift: %d candidates found", len(shift_rankings) if shift_rankings is not None else 0)

    out_dir = ROOT / cfg["output"]["dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    pulse = market_volume_pulse(last_bars)
    if pulse["summary"]:
        pulse_row = dict(pulse["summary"], as_of=now_ist.strftime("%Y-%m-%d %H:%M:%S"))
        pulse_summary_path = out_dir / f"{today_str}_market_pulse.csv"
        pd.DataFrame([pulse_row]).to_csv(pulse_summary_path, index=False)
        pulse_detail_path = out_dir / f"{today_str}_market_pulse_detail.csv"
        pd.DataFrame(pulse["by_symbol"]).to_csv(pulse_detail_path, index=False)

        # Append (not overwrite) to a running intraday history so the
        # dashboard can chart how buy/sell volume has shifted through the
        # day, not just show the latest 5-min snapshot.
        pulse_history_path = out_dir / f"{today_str}_market_pulse_history.csv"
        history_df = pd.DataFrame([pulse_row])
        history_df.to_csv(pulse_history_path, mode="a", index=False, header=not pulse_history_path.exists())

        s = pulse["summary"]
        log.info("Market pulse: %.1f%% buy vol / %.1f%% sell vol across %d symbols (%d up / %d down)",
                  s["buy_volume_pct"], s["sell_volume_pct"], s["n_symbols"], s["advancers"], s["decliners"])

    shift_path = out_dir / f"{today_str}_momentum_shift.csv"
    if shift_rankings is not None and not shift_rankings.empty:
        shift_rankings.to_csv(shift_path, index=False)
        print("\n--- Momentum shift (acceleration/fading detected in the last 10 min) ---")
        print(shift_rankings[["rank", "symbol", "classification", "prior_5min_return_pct", "recent_5min_return_pct", "shift_pct", "price", "volume_confirmed"]].to_string(index=False))
        print(f"Full detail written to: {shift_path}")
    else:
        log.info("No momentum-shift candidates this run -- leaving prior CSV (if any) in place rather than overwriting with empty.")

    print(f"\nRun took {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
