#!/usr/bin/env python3
"""F&O (futures + index options) and MCX commodities screener. Requires Kite
(no yfinance fallback -- NSE F&O and MCX data isn't available there). Runs on
its own cron, separate from run_daily.py, since this is a fundamentally
different, higher-risk instrument class (leverage, expiry/rollover effects).

Universes are small and curated on purpose (see data/fo_universe.py) --
Kite's historical-data rate limit makes scanning the full F&O universe
(tens of thousands of option contracts alone) impractical, same constraint
that kept Kite out of the equity pipeline."""
import json
import os
import sys
import time
from datetime import datetime, time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # archive/ moved out of repo root -- see archive/README.md

from common.utils import ROOT, get_logger, load_config
from data.fo_price_fetch import get_ohlc_with_oi, get_quotes_with_oi
from data.fo_universe import (
    OPTION_INDICES,
    _get_kite,
    get_commodities_universe,
    get_futures_universe,
    get_option_chain,
)
from signals.futures_signal import build_futures_rankings
from signals.options_signal import build_options_summary

log = get_logger("run_fo_commodities")

DISCLAIMER = (
    "FUTURES/OPTIONS/COMMODITIES are LEVERAGED instruments -- losses can "
    "exceed your margin. This is a research signal only, treat it with at "
    "least as much caution as the equity signals, more given the leverage. "
    "Options summary is an index-wide positioning read (PCR), NOT a "
    "per-contract buy signal -- strike/expiry selection needs your own "
    "risk/time-horizon judgment."
)

IST = ZoneInfo("Asia/Kolkata")
WINDOW_START = dtime(9, 20)
WINDOW_END = dtime(15, 30)

PCR_CACHE_PATH = ROOT / "data_cache" / "pcr_history.json"


def within_window(now_ist: datetime = None) -> bool:
    now_ist = now_ist or datetime.now(IST)
    if now_ist.weekday() >= 5:
        return False
    return WINDOW_START <= now_ist.time() <= WINDOW_END


def _load_prev_pcr() -> dict:
    if not PCR_CACHE_PATH.exists():
        return {}
    try:
        return json.loads(PCR_CACHE_PATH.read_text())
    except json.JSONDecodeError:
        return {}


def _save_pcr(pcr_by_index: dict) -> None:
    PCR_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    PCR_CACHE_PATH.write_text(json.dumps(pcr_by_index))


def main():
    started = time.time()
    now_ist = datetime.now(IST)
    force = "--force" in sys.argv or os.environ.get("FORCE_RUN") == "1"
    if not within_window(now_ist) and not force:
        log.info("Outside F&O window (%s IST) -- skipping. (--force to override)", now_ist.strftime("%H:%M"))
        return

    cfg = load_config()
    if not cfg.get("kite", {}).get("api_key_env") or not os.environ.get(cfg["kite"]["api_key_env"]):
        log.error("Kite not configured (KITE_API_KEY missing) -- this segment has no yfinance fallback, cannot run.")
        sys.exit(1)

    log.info("=== F&O/Commodities run starting: %s IST ===", now_ist.strftime("%Y-%m-%d %H:%M:%S"))
    kite = _get_kite(cfg)

    # --- Futures ---
    futures_contracts = get_futures_universe(kite, cfg)
    futures_ohlc = get_ohlc_with_oi(kite, futures_contracts)
    futures_quotes = get_quotes_with_oi(kite, futures_contracts, "NFO")
    futures_rankings = build_futures_rankings(futures_ohlc, futures_contracts, cfg, futures_quotes)
    log.info("Futures: %d contracts scored", len(futures_rankings))

    # --- Commodities (same scoring logic as futures) ---
    commodity_contracts = get_commodities_universe(kite, cfg)
    commodity_ohlc = get_ohlc_with_oi(kite, commodity_contracts)
    commodity_quotes = get_quotes_with_oi(kite, commodity_contracts, "MCX")
    commodity_rankings = build_futures_rankings(commodity_ohlc, commodity_contracts, cfg, commodity_quotes)
    log.info("Commodities: %d contracts scored", len(commodity_rankings))

    # --- Options (index-wide PCR only) ---
    prev_pcr = _load_prev_pcr()
    options_summaries = []
    new_pcr = {}
    for index_name in OPTION_INDICES:
        chain = get_option_chain(index_name, kite, cfg)
        if not chain:
            continue
        chain_data = get_quotes_with_oi(kite, [{"symbol": c["tradingsymbol"]} for c in chain], "NFO")
        summary = build_options_summary(chain_data, index_name, prev_pcr.get(index_name), cfg)
        options_summaries.append(summary)
        if summary["pcr"] is not None:
            new_pcr[index_name] = summary["pcr"]
    _save_pcr(new_pcr)
    log.info("Options: %d index summaries computed", len(options_summaries))

    out_dir = ROOT / cfg["output"]["dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    today_str = datetime.now().strftime("%Y-%m-%d")

    if not futures_rankings.empty:
        futures_rankings.to_csv(out_dir / f"{today_str}_futures.csv", index=False)
    if not commodity_rankings.empty:
        commodity_rankings.to_csv(out_dir / f"{today_str}_commodities.csv", index=False)
    if options_summaries:
        import pandas as pd
        pd.DataFrame(options_summaries).to_csv(out_dir / f"{today_str}_options.csv", index=False)

    print("\n" + "=" * 70)
    print(DISCLAIMER)
    print("=" * 70)

    if not futures_rankings.empty:
        print("\n--- Futures (technical + OI buildup + buy/sell order-book pressure) ---")
        print(futures_rankings[["rank", "symbol", "signal", "composite_score", "oi_buildup", "price_change_pct", "oi_change_pct", "buy_pct", "sell_pct", "last_price"]].to_string(index=False))

    if not commodity_rankings.empty:
        print("\n--- Commodities (MCX, technical + OI buildup + buy/sell order-book pressure) ---")
        print(commodity_rankings[["rank", "symbol", "signal", "composite_score", "oi_buildup", "price_change_pct", "oi_change_pct", "buy_pct", "sell_pct", "last_price"]].to_string(index=False))

    if options_summaries:
        print("\n--- Options positioning (index-wide PCR, not a per-contract signal) ---")
        for s in options_summaries:
            print(f"{s['index']}: PCR={s['pcr']} (change: {s.get('pcr_change')}) -- {s['read']}")

    print(f"\nRun took {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
