#!/usr/bin/env python3
"""Pre-market outlook: ranks stocks using fresh/live news (sentiment level +
trend) and the previous day's technical setup -- deliberately NOT a
prediction of the opening gap itself (see the honest caveat below and the
one already given about pre-market gap prediction being one of the hardest
problems in trading). This is "what does overnight news + yesterday's setup
suggest is worth watching at open", not "here's tomorrow's exact move".

No opening-range component here on purpose: the market hasn't opened yet, so
there's no first-hour data to observe. Runs on its own pre-market cron
window (before 09:15 IST), separate from run_daily.py's post-first-hour
window."""
import os
import sys
import time
from datetime import datetime, time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # archive/ moved out of repo root -- see archive/README.md

from common.utils import ROOT, get_logger, load_config
from data.flows_fetch import fetch_bulk_block_deals, fetch_fii_dii
from data.news_fetch import fetch_all as fetch_news
from data.nse_universe import build_matcher, fetch_universe
from data.price_fetch import get_price_source
from signals.flows import bulk_block_scores
from signals.scoring import build_rankings, top_and_bottom
from signals.sentiment import score_by_ticker
from signals.technical import score_all as score_technical

log = get_logger("run_premarket")

DISCLAIMER = (
    "PRE-MARKET OUTLOOK -- based on overnight/live news sentiment (including "
    "its recent trend) and the PREVIOUS trading day's technical setup. This "
    "does NOT predict the opening gap itself and has no first-hour "
    "confirmation behind it (market hasn't opened) -- treat as a watchlist "
    "for what to look at when trading starts, not a forecast of tomorrow's move."
)

IST = ZoneInfo("Asia/Kolkata")
WINDOW_START = dtime(6, 0)   # early enough to pick up overnight global cues via news
WINDOW_END = dtime(9, 14)    # stop once market actually opens -- run_daily.py takes over


def within_premarket_window(now_ist: datetime = None) -> bool:
    now_ist = now_ist or datetime.now(IST)
    if now_ist.weekday() >= 5:
        return False
    return WINDOW_START <= now_ist.time() <= WINDOW_END


def main():
    started = time.time()
    now_ist = datetime.now(IST)
    force = "--force" in sys.argv or os.environ.get("FORCE_RUN") == "1"
    if not within_premarket_window(now_ist) and not force:
        log.info("Outside pre-market window (%s IST) -- skipping. (--force to override)", now_ist.strftime("%H:%M"))
        return

    cfg = load_config()
    log.info("=== Pre-market run starting: %s IST ===", now_ist.strftime("%Y-%m-%d %H:%M:%S"))

    universe = fetch_universe(cfg)
    matcher = build_matcher(cfg)
    symbols = universe["symbol"].tolist()
    log.info("Universe: %d NSE-listed equities", len(symbols))

    articles = fetch_news(cfg)
    log.info("Live news: %d articles fetched", len(articles))
    sentiment = score_by_ticker(articles, matcher)
    log.info("Sentiment: %d tickers with news matches", len(sentiment))

    price_source = get_price_source(cfg)
    ohlc = price_source.get_ohlc(symbols, days=cfg["price"]["history_days"])
    log.info("Prices: OHLC fetched for %d/%d tickers (most recent bar = previous trading day's close)", len(ohlc), len(symbols))
    technical = score_technical(ohlc, cfg["scoring"]["min_price"], cfg["scoring"]["min_avg_volume"])

    fii_dii = fetch_fii_dii(cfg)
    deals = fetch_bulk_block_deals(cfg)

    # No opening_range/ml_scores -- market hasn't opened, no first-hour data
    # to feed the ML model's usual feature set either.
    full_rankings = build_rankings(technical, sentiment, deals, fii_dii, None, None, cfg, full=True)

    if full_rankings.empty:
        log.error("No rankings produced -- check upstream fetch failures above.")
        sys.exit(1)

    max_price = cfg["scoring"].get("max_price")
    picks_universe = full_rankings[full_rankings["is_liquid"]]
    if max_price:
        picks_universe = picks_universe[picks_universe["last_price"] <= max_price]
    rankings = top_and_bottom(picks_universe, "composite_score", cfg["scoring"]["top_n"])

    out_dir = ROOT / cfg["output"]["dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    today_str = datetime.now().strftime("%Y-%m-%d")
    out_path = out_dir / f"{today_str}_premarket.csv"
    rankings.to_csv(out_path, index=False)
    full_rankings.to_csv(out_dir / f"{today_str}_all_scored_premarket.csv", index=False)

    print("\n" + "=" * 70)
    print(DISCLAIMER)
    print("=" * 70)
    print(rankings[["rank", "symbol", "signal", "composite_score", "technical_score", "sentiment_score", "sentiment_trend", "last_price"]].to_string(index=False))
    print(f"\nFull detail written to: {out_path}")
    print(f"Run took {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
