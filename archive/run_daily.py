#!/usr/bin/env python3
"""Daily orchestrator: fetch universe/news/prices/flows -> observe the first
hour of trading -> score -> rank -> write output. Runs on a 15-minute cron
throughout the trading day for near-real-time picks; refuses to do the heavy
fetch outside 10:15 AM-3:30 PM IST (first-hour observation window through
market close) so off-hours cron firings are a no-op, not a wasted 5-minute
fetch of stale/no data."""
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
from data.price_fetch import get_buy_sell_pct, get_price_source, patch_gaps_with_kite
from notify.kite_health import check_kite_data_health
from notify.portfolio_alerts import check_all_portfolios
from signals import ml_model
from signals.chart_indicators import score_universe_breakouts, score_universe_intraday, score_universe_pressure, score_universe_range_trading, score_universe_swing, score_universe_volume_intensity
from signals.flows import bulk_block_scores
from signals.opening_range import score_all as score_opening_range
from signals.scoring import build_intraday_rankings, build_rankings, top_and_bottom
from signals.sentiment import score_by_ticker
from signals.technical import score_all as score_technical

log = get_logger("run_daily")

DISCLAIMER = (
    "This output is a research/screening signal generated from free news and "
    "market data. It is NOT investment advice, is not guaranteed to be "
    "profitable, and should be validated against backtest/backtest.py results "
    "before you rely on it with real capital."
)

IST = ZoneInfo("Asia/Kolkata")
WINDOW_START = dtime(10, 15)  # first hour of trading needs to have actually happened
WINDOW_END = dtime(15, 30)    # NSE close

# swing_day_assessment's lookback_years=5 default needs a REAL ~5 years of
# daily bars -- cfg["price"]["history_days"] (260, tuned for SMA200) is not
# nearly enough and was silently capping every Range Trading feasibility/
# confidence read to ~1 year of data. A dedicated fetch, only for this
# feature, avoids slowing down every other signal with a much bigger
# per-ticker history it doesn't need.
RANGE_TRADING_HISTORY_DAYS = 1900  # ~5.2 calendar years -> ~1300 trading days, comfortably above the 252*5=1260 swing_day_assessment actually looks at


def within_trading_window(now_ist: datetime = None) -> bool:
    now_ist = now_ist or datetime.now(IST)
    if now_ist.weekday() >= 5:  # Sat/Sun
        return False
    return WINDOW_START <= now_ist.time() <= WINDOW_END


def main():
    started = time.time()
    now_ist = datetime.now(IST)
    force = "--force" in sys.argv or os.environ.get("FORCE_RUN") == "1"
    if not within_trading_window(now_ist) and not force:
        log.info("Outside trading window (%s IST) -- skipping this run, nothing to do. (--force to override)", now_ist.strftime("%H:%M"))
        return

    cfg = load_config()
    log.info("=== Run starting: %s IST ===", now_ist.strftime("%Y-%m-%d %H:%M:%S"))

    universe = fetch_universe(cfg)
    matcher = build_matcher(cfg)
    symbols = universe["symbol"].tolist()
    log.info("Universe: %d NSE-listed equities", len(symbols))

    articles = fetch_news(cfg)
    log.info("News: %d articles fetched", len(articles))
    sentiment = score_by_ticker(articles, matcher)
    log.info("Sentiment: %d tickers with news matches", len(sentiment))

    price_source = get_price_source(cfg)
    ohlc = price_source.get_ohlc(symbols, days=cfg["price"]["history_days"])
    log.info("Prices: OHLC fetched for %d/%d tickers", len(ohlc), len(symbols))
    technical = score_technical(ohlc, cfg["scoring"]["min_price"], cfg["scoring"]["min_avg_volume"])

    # Pure-technical indicator scores (SMA20/50/200+MACD+RSI+ADX+OBV+Volume
    # for swing, VWAP+Volume+EMA12/26+RSI+ADX+Stochastic+15-min-momentum for
    # intraday) -- no sentiment/news/institutional-flow/ML in these at all,
    # unlike the composite score below. (Market Pressure below is the one
    # exception -- it blends in news sentiment as its own component.)
    #
    # Swing reuses the daily OHLC just fetched above (no extra cost). Intraday
    # does NOT -- daily-bar VWAP/RSI/EMA describe the whole fetched window,
    # not "right now", and can read bullish on paper for a name that's
    # actually rolling over in the current session (this produced real bad
    # picks, e.g. a thin/choppy name flagged "bullish intraday" off stale
    # daily structure alone). So intraday gets its own same-day 5-min-bar
    # fetch, restricted to a stricter min_avg_volume_intraday liquidity floor
    # -- the general min_avg_volume gate is loose enough to admit names that
    # are technically not illiquid but don't trade enough minute-to-minute
    # to support a real intraday read.
    indicator_swing_df = score_universe_swing(ohlc)
    max_price = cfg["scoring"].get("max_price")
    min_avg_volume_intraday = cfg["scoring"].get("min_avg_volume_intraday", 300000)
    intraday_candidates = [
        sym for sym, t in technical.items()
        if t.get("avg_volume_20d", 0) >= min_avg_volume_intraday
        and t["last_price"] >= cfg["scoring"]["min_price"]
        and (not max_price or t["last_price"] <= max_price)
    ]
    log.info("Fetching 1mo of 5-min bars for %d/%d tickers clearing the stricter intraday liquidity floor (avg vol >= %d)",
              len(intraday_candidates), len(technical), min_avg_volume_intraday)
    # period="1mo" (not "1d") -- the extra history feeds time-of-day RVOL
    # (compute_time_of_day_rvol), which compares today's volume at each
    # clock-time slot to the historical average for that same slot instead
    # of a blunt whole-session average. Only today's bars are used for the
    # indicator computation itself; see _today_bars_and_rvol in chart_indicators.py.
    intraday_bars = price_source.get_intraday_ohlc(intraday_candidates, period="1mo", interval="5m")
    indicator_intraday_df = score_universe_intraday(intraday_bars)
    # Market Pressure Score reuses the exact same 5-min bars just fetched
    # above -- no extra cost -- to rank the same intraday-liquid universe by
    # the 0-100 momentum/RVOL/breakout/order-flow/VWAP composite instead of
    # the bull-vs-bear indicator score.
    pressure_df = score_universe_pressure(intraday_bars, sentiment=sentiment)
    # Confirmed breakouts -- Pressure -> Confirmation -> Entry -> Stop-loss.
    # Deliberately NOT the same list as top Market Pressure: pressure alone
    # (volume/momentum) can be absorption or a spike about to reverse: this
    # only keeps names where price has actually closed above resistance on
    # a strong-bodied candle with volume behind it, and vetoes a name whose
    # prior bar spiked and is already fading. Same bars, no extra fetch.
    breakout_df = score_universe_breakouts(intraday_bars, daily_ohlc=ohlc)
    # Volume intensity -- how hard each stock is trading vs the REST OF
    # TODAY'S universe (not vs its own history like RVOL) -- lets the chart
    # page answer "how does this stock's volume compare to today's busiest
    # stock". Same bars, no extra fetch.
    volume_intensity_df = score_universe_volume_intensity(intraday_bars)
    # Range trading -- a THIRD intraday pattern distinct from breakouts:
    # stocks stuck in a tight, low-ADX range right now, with price sitting
    # near the bottom of that range. Same intraday bars, no extra fetch there.
    # EXPERIMENTAL (range_trading_signal itself, not backtested), but the
    # swing-day check needs a REAL 5-year daily history (see
    # RANGE_TRADING_HISTORY_DAYS above) -- `ohlc` above is only
    # history_days=260 (~1yr, tuned for SMA200), nowhere near enough for
    # swing_day_assessment's lookback_years=5, so this gets its own fetch.
    range_daily_ohlc = price_source.get_ohlc(symbols, days=RANGE_TRADING_HISTORY_DAYS)
    # yfinance can have a genuine missing bar for a single stock even on an
    # ordinary trading day (confirmed: FEDERALBNK) -- patch just the
    # handful of affected symbols from Kite rather than anchoring
    # "prior close" on stale data. No-ops if Kite isn't configured.
    range_daily_ohlc = patch_gaps_with_kite(range_daily_ohlc, cfg, today=now_ist.date())
    range_trading_df = score_universe_range_trading(intraday_bars, daily_ohlc=range_daily_ohlc, sentiment=sentiment, today=now_ist.date())
    log.info("Indicator scores: %d swing, %d intraday, %d market-pressure, %d confirmed breakouts, %d volume-intensity, %d range-trading (pure technical, no ML/sentiment)",
              len(indicator_swing_df), len(indicator_intraday_df), len(pressure_df), len(breakout_df), len(volume_intensity_df), len(range_trading_df))

    log.info("Enriching with real order-book buy/sell pressure (Kite quotes, if configured)")
    buy_sell_symbols = list(technical.keys())
    buy_sell = get_buy_sell_pct(buy_sell_symbols, cfg)
    for sym, bs in buy_sell.items():
        if sym in technical:
            technical[sym]["buy_pct"] = bs["buy_pct"]
            technical[sym]["sell_pct"] = bs["sell_pct"]
    check_kite_data_health(buy_sell, buy_sell_symbols, cfg)

    log.info("Observing first hour of trading (09:15-10:15 IST) for opening-range signal")
    opening_range_bars = price_source.get_opening_range(list(technical.keys()))
    prev_close = {sym: df["close"].iloc[-1] for sym, df in ohlc.items() if not df.empty}
    opening_range = score_opening_range(opening_range_bars, prev_close)
    log.info("Opening-range: %d/%d tickers had first-hour data", len(opening_range), len(technical))

    fii_dii = fetch_fii_dii(cfg)
    deals = fetch_bulk_block_deals(cfg)
    deal_scores = bulk_block_scores(deals)

    ml_bundle = ml_model.load_model(cfg) if cfg.get("ml", {}).get("enabled") else None
    ml_scores = ml_model.score_all(technical, sentiment, deal_scores, ml_bundle) if ml_bundle else {}
    log.info("ML model: %s", f"scored {len(ml_scores)} tickers" if ml_scores else "not available, using rule-based composite only")

    full_rankings = build_rankings(technical, sentiment, deals, fii_dii, opening_range, ml_scores, cfg, full=True)
    full_intraday = build_intraday_rankings(technical, opening_range, sentiment, cfg, full=True)

    if full_rankings.empty:
        log.error("No rankings produced -- check upstream fetch failures above.")
        sys.exit(1)

    # Search covers the full universe (full_rankings/full_intraday -- every
    # NSE stock with enough price history, liquid or not, any price); the
    # picks list is where the <=max_price and liquidity preferences actually
    # apply, since that's what you'd act on. (max_price already read above.)
    picks_universe = full_rankings[full_rankings["is_liquid"]]
    if max_price:
        picks_universe = picks_universe[picks_universe["last_price"] <= max_price]
    intraday_universe = full_intraday[full_intraday["is_liquid"]] if not full_intraday.empty else full_intraday
    if max_price and not intraday_universe.empty:
        intraday_universe = intraday_universe[intraday_universe["last_price"] <= max_price]

    rankings = top_and_bottom(picks_universe, "composite_score", cfg["scoring"]["top_n"])
    intraday_rankings = top_and_bottom(intraday_universe, "intraday_score", cfg["scoring"]["top_n"]) if not intraday_universe.empty else intraday_universe

    # Portfolio loss alerts -- uses current prices from the technical scan,
    # independent of whatever made today's picks list.
    current_prices = {sym: t["last_price"] for sym, t in technical.items()}
    portfolio_cfg = cfg.get("portfolio", {})
    check_all_portfolios(current_prices, portfolio_cfg.get("loss_alert_threshold_pct", -5.0))

    # Scalp and momentum-shift signals now run on their own dedicated crons
    # (run_scalp.py from 9:15 AM, run_momentum_shift.py from 9:20 AM) instead
    # of here -- neither needs the confirmed-first-hour gate the rest of this
    # pipeline waits for, and running them inside this 10:15 AM-gated script
    # meant they missed the most active part of the session (market open).

    out_dir = ROOT / cfg["output"]["dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    today_str = datetime.now().strftime("%Y-%m-%d")
    out_path = out_dir / f"{today_str}_picks.csv"
    rankings.to_csv(out_path, index=False)

    intraday_path = out_dir / f"{today_str}_intraday.csv"
    if not intraday_rankings.empty:
        intraday_rankings.to_csv(intraday_path, index=False)

    # Full scored universe, for on-demand stock search (not just the top_n)
    full_rankings.to_csv(out_dir / f"{today_str}_all_scored.csv", index=False)
    if not full_intraday.empty:
        full_intraday.to_csv(out_dir / f"{today_str}_all_scored_intraday.csv", index=False)

    # Pure-technical swing rankings -- same liquidity/price-cap filter as the
    # composite picks above, so the home page's "top setups" isn't dominated
    # by illiquid penny stocks that happen to score well on paper. (Intraday
    # rankings were already restricted to the stricter intraday liquidity
    # floor before their 5-min-bar fetch above, so no further filtering needed.)
    liquid_symbols = {
        sym for sym, t in technical.items()
        if t.get("is_liquid") and (not max_price or t["last_price"] <= max_price)
    }
    indicator_swing_liquid = indicator_swing_df[indicator_swing_df["symbol"].isin(liquid_symbols)] if not indicator_swing_df.empty else indicator_swing_df

    indicator_swing_top = top_and_bottom(indicator_swing_liquid, "score", cfg["scoring"]["top_n"]) if not indicator_swing_liquid.empty else indicator_swing_liquid
    indicator_intraday_top = top_and_bottom(indicator_intraday_df, "score", cfg["scoring"]["top_n"]) if not indicator_intraday_df.empty else indicator_intraday_df

    if not indicator_swing_top.empty:
        indicator_swing_top.to_csv(out_dir / f"{today_str}_swing_indicators.csv", index=False)
    if not indicator_intraday_top.empty:
        # NOT "..._indicator_intraday.csv" -- that suffix collides with the
        # dashboard's existing `*_intraday.csv` glob for the real intraday-picks file.
        indicator_intraday_top.to_csv(out_dir / f"{today_str}_intraday_indicators.csv", index=False)

    # Market Pressure Score top stocks -- already sorted highest-pressure-first
    # by score_universe_pressure, just take the top slice (this is a single
    # ranked list, not a bull/bottom split like the indicator scores above).
    pressure_top = pressure_df.head(cfg["scoring"]["top_n"])
    if not pressure_top.empty:
        pressure_top.to_csv(out_dir / f"{today_str}_market_pressure.csv", index=False)

    # Confirmed-breakout list is already just the STRONG BUY names (usually
    # a short list) -- write whatever came out, not capped to top_n.
    if not breakout_df.empty:
        breakout_df.to_csv(out_dir / f"{today_str}_breakouts.csv", index=False)

    if not volume_intensity_df.empty:
        volume_intensity_df.to_csv(out_dir / f"{today_str}_volume_intensity.csv", index=False)

    if not range_trading_df.empty:
        range_trading_df.to_csv(out_dir / f"{today_str}_range_trading.csv", index=False)

    print("\n" + "=" * 70)
    print(DISCLAIMER)
    print("=" * 70)
    print("\n--- Swing composite (technical/sentiment/flows-weighted) ---")
    print(rankings[["rank", "symbol", "signal", "composite_score", "technical_score", "sentiment_score", "opening_range_score", "last_price", "target_price", "stop_loss_price"]].to_string(index=False))
    print(f"Full detail written to: {out_path}")

    if not intraday_rankings.empty:
        print("\n--- Intraday picks (same-day, entry now -> 3:30 PM close) ---")
        print(intraday_rankings[["rank", "symbol", "signal", "intraday_score", "last_price", "est_eod_return_pct", "target_price", "stop_loss_price"]].to_string(index=False))
        print(f"Full detail written to: {intraday_path}")

    if not indicator_swing_top.empty:
        print("\n--- Indicator swing setups (pure technical: SMA20/50/200+MACD+RSI+ADX+OBV+Volume, no ML/sentiment) ---")
        print(indicator_swing_top[["rank", "symbol", "score", "label", "last_price"]].to_string(index=False))

    if not indicator_intraday_top.empty:
        print("\n--- Indicator intraday setups (pure technical: VWAP+Volume+EMA12/26+RSI+ADX+Stochastic) ---")
        print(indicator_intraday_top[["rank", "symbol", "score", "label", "last_price"]].to_string(index=False))

    if not pressure_top.empty:
        print("\n--- Market Pressure Score top stocks (momentum+RVOL+breakout+order-flow+VWAP composite) ---")
        print(pressure_top[["symbol", "total", "label", "last_price"]].to_string(index=False))

    if not breakout_df.empty:
        print("\n--- Confirmed breakouts (Pressure -> Confirmation -> Entry -> Stop-loss, STRONG BUY only) ---")
        print(breakout_df[["symbol", "resistance", "entry", "target", "stop"]].to_string(index=False))

    print(f"\nRun took {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
