#!/usr/bin/env python3
"""Standalone scalp-signal orchestrator, decoupled from run_daily.py's
10:15 AM gate -- like momentum-shift, this is a rolling recent-window scan
that works from market open onward and doesn't need a confirmed first hour,
so it starts at 9:15 AM and is meant to be cron'd every few minutes.

Shares the once-a-day technical baseline cache with run_momentum_shift.py
(common/technical_baseline.py) -- whichever of the two scripts fires first
each morning pays the ~2080-ticker OHLC fetch cost, the other just reads the
cache."""
import os
import sys
import time
from datetime import datetime, time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # archive/ moved out of repo root -- see archive/README.md

from common.technical_baseline import get_or_build_technical_baseline
from common.utils import ROOT, get_logger, load_config
from data.price_fetch import get_price_source
from signals.scalp_signal import build_scalp_rankings

log = get_logger("run_scalp")

IST = ZoneInfo("Asia/Kolkata")
WINDOW_START = dtime(9, 15)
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
        log.info("Outside scalp window (%s IST) -- skipping. (--force to override)", now_ist.strftime("%H:%M"))
        return

    cfg = load_config()
    scalp_cfg = cfg.get("scalp", {})
    if not scalp_cfg.get("enabled", True):
        log.info("scalp disabled in config -- skipping.")
        return

    log.info("=== Scalp run starting: %s IST ===", now_ist.strftime("%Y-%m-%d %H:%M:%S"))
    today_str = now_ist.strftime("%Y-%m-%d")
    technical = get_or_build_technical_baseline(cfg, today_str)

    price_source = get_price_source(cfg)
    window_minutes = scalp_cfg.get("window_minutes", 10)
    log.info("Scanning recent %d-minute window for scalp candidates (%d tickers)", window_minutes, len(technical))
    recent_window = price_source.get_recent_window(list(technical.keys()), window_minutes)
    scalp_rankings = build_scalp_rankings(recent_window, technical, cfg)
    log.info("Scalp: %d candidates found", len(scalp_rankings) if scalp_rankings is not None else 0)

    out_dir = ROOT / cfg["output"]["dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    scalp_path = out_dir / f"{today_str}_scalp.csv"
    if scalp_rankings is not None and not scalp_rankings.empty:
        scalp_rankings.to_csv(scalp_path, index=False)
        print("\n--- EXPERIMENTAL scalp signal (low-priced, Rs 1+ move, rolling recent window) ---")
        print("HIGH RISK: thin windows, low-priced/illiquid names, no slippage modeling. Signal only, size at your own judgment.")
        print(scalp_rankings[["rank", "symbol", "signal", "price", "current_price", "move_rs", "potential_move_rs", "volume_ratio"]].to_string(index=False))
        print(f"Full detail written to: {scalp_path}")
    else:
        log.info("No scalp candidates this run -- leaving prior CSV (if any) in place rather than overwriting with empty.")

    print(f"\nRun took {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
