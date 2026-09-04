#!/usr/bin/env python3
"""Checks every held stock across every user's portfolio against the
swing-trade sell-trigger rules and emails an alert the moment one fires --
cron'd every 5 min during market hours for near-immediate delivery. Only
fetches OHLC for symbols someone actually holds (a handful, typically), not
the full NSE universe, so this stays cheap and fast at any cadence."""
import sys
import time
from datetime import datetime, time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # archive/ moved out of repo root -- see archive/README.md

from common.utils import ROOT, get_logger, load_config
from data.price_fetch import get_price_source
from notify.sell_signal_alerts import all_held_symbols, check_sell_signals

log = get_logger("run_sell_alerts")

IST = ZoneInfo("Asia/Kolkata")
WINDOW_START = dtime(9, 15)
WINDOW_END = dtime(15, 30)


def within_trading_window(now_ist: datetime = None) -> bool:
    now_ist = now_ist or datetime.now(IST)
    if now_ist.weekday() >= 5:
        return False
    return WINDOW_START <= now_ist.time() <= WINDOW_END


def _load_scored_targets(cfg: dict, symbols: set) -> dict:
    """Best-effort {symbol: {'target_price', 'stop_loss_price'}} from today's
    scored CSV, if it exists yet -- optional enrichment, not required for the
    sell-trigger checks that don't depend on it (trend break, momentum fade,
    OBV divergence)."""
    out_dir = ROOT / cfg["output"]["dir"]
    files = sorted(out_dir.glob("*_all_scored.csv")) if out_dir.exists() else []
    if not files:
        return {}
    try:
        sdf = pd.read_csv(files[-1])
    except Exception as e:
        log.warning("Couldn't read scored file for target/stop enrichment (non-fatal): %s", e)
        return {}
    sdf = sdf[sdf["symbol"].isin(symbols)]
    return {
        row["symbol"]: {"target_price": row.get("target_price"), "stop_loss_price": row.get("stop_loss_price")}
        for _, row in sdf.iterrows()
    }


def main():
    started = time.time()
    now_ist = datetime.now(IST)
    force = "--force" in sys.argv
    if not within_trading_window(now_ist) and not force:
        log.info("Outside trading window (%s IST) -- skipping. (--force to override)", now_ist.strftime("%H:%M"))
        return

    cfg = load_config()
    symbols = all_held_symbols()
    if not symbols:
        log.info("No portfolio holdings across any user -- nothing to check.")
        return

    log.info("Checking sell signals for %d held symbol(s)", len(symbols))
    price_source = get_price_source(cfg)
    ohlc = price_source.get_ohlc(list(symbols), days=252)
    scored_targets = _load_scored_targets(cfg, symbols)

    check_sell_signals(ohlc, scored_targets)
    log.info("Sell-signal check done in %.1fs", time.time() - started)


if __name__ == "__main__":
    main()
