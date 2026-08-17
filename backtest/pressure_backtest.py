"""Walk-forward validation of market_pressure_score -- unlike
breakout_confirmation_signal (a discrete trade signal, backtested in
backtest/intraday_backtest.py by simulating entry/target/stop), Market
Pressure is a continuous 0-100 ranking, not a trade trigger. The right
question for a ranking isn't "did it win" but "does a higher score actually
predict a better forward return" -- so this samples the score at many bars
across many sessions and checks whether score buckets separate cleanly in
their subsequent price action, with strict no-lookahead (same walk-forward
discipline as the breakout backtest).

Two components run in a fallback/neutral mode here that differs from a live
chart-page call: order-flow (no historical Kite order-book quotes available,
so it always uses the ADX+DI proxy) and news sentiment (no historical GDELT
backtest wired in for 5-min bars, so it's always neutral/7.5). Both are
already documented fallbacks in market_pressure_score itself for when live
data isn't available -- this backtest exercises exactly that mode, not the
full live blend, and the report says so explicitly.

Usage: python -m backtest.pressure_backtest [--universe-limit 40] [--stride 6]
Writes backtest/pressure_samples.csv and prints a bucketed report.
"""
import argparse
from datetime import timedelta

import pandas as pd

from backtest.intraday_backtest import (
    LOOKBACK_DAYS,
    MIN_BARS,
    WARMUP_DAYS,
    _all_universe_symbols,
    _select_liquid_universe,
    _slot_rvol_baseline,
)
from common.utils import ROOT, get_logger, load_config
from data.price_fetch import get_price_source
from signals.chart_indicators import compute_chart_payload, market_pressure_score

log = get_logger(__name__)

BUCKETS = [
    (0, 30, "Strong bearish (<30)"),
    (30, 45, "Bearish (30-45)"),
    (45, 65, "Neutral (45-65)"),
    (65, 80, "Bullish (65-80)"),
    (80, 101, "Strong bullish (80+)"),
]


def run_pressure_backtest(cfg: dict = None, universe_limit: int = 40, stride: int = 6, all_stocks: bool = False) -> dict:
    """`stride` samples every Nth bar (6 = ~30 min cadence) instead of every
    single 5-min bar -- a ranking's predictive power doesn't need bar-by-bar
    resolution to measure, and this keeps runtime reasonable while still
    producing thousands of samples across the universe."""
    cfg = cfg or load_config()
    scfg = cfg["scoring"]
    if all_stocks:
        symbols = _all_universe_symbols(cfg)
        log.info("Running the FULL NSE universe (no liquidity pre-filter) for Market Pressure backtest: %d symbols", len(symbols))
    else:
        log.info("Selecting top %d liquid tickers for Market Pressure backtest", universe_limit)
        symbols = _select_liquid_universe(cfg, universe_limit)

    price_source = get_price_source()
    log.info("Fetching 60d of 5-min bars for %d tickers", len(symbols))
    bars_by_symbol = price_source.get_intraday_ohlc(symbols, period="60d", interval="5m")
    daily_by_symbol = price_source.get_ohlc(symbols, days=30) if all_stocks else {}

    rows = []
    for symbol, full_df in bars_by_symbol.items():
        full_df = full_df.dropna(how="all")
        if full_df.empty:
            continue
        if all_stocks:
            daily_df = daily_by_symbol.get(symbol)
            if daily_df is None or daily_df.empty:
                continue
            last_close = float(daily_df["close"].iloc[-1])
            if last_close < scfg["min_price"] or last_close > scfg.get("max_price", 1e9):
                continue
        dates = sorted(full_df.index.normalize().unique())
        if len(dates) <= WARMUP_DAYS:
            continue

        for day in dates[WARMUP_DAYS:]:
            day_df = full_df[full_df.index.normalize() == day]
            if len(day_df) < MIN_BARS:
                continue

            prior_mask = (full_df.index.normalize() < day) & (full_df.index.normalize() >= day - timedelta(days=LOOKBACK_DAYS * 3))
            prior_bars = full_df[prior_mask]
            prior_dates = sorted(prior_bars.index.normalize().unique())[-LOOKBACK_DAYS:]
            prior_bars = prior_bars[prior_bars.index.normalize().isin(prior_dates)]
            slot_baseline = _slot_rvol_baseline(prior_bars) if not prior_bars.empty else pd.Series(dtype=float)

            # Precompute the day's full indicator series once (backward-looking
            # indicators only, so this is bit-identical to the old per-bar
            # recomputation -- see the same optimization + verification in
            # intraday_backtest.py) instead of recomputing from scratch on
            # every sampled bar.
            full_day_payload = compute_chart_payload(day_df)
            closes = day_df["close"].to_numpy(dtype=float)
            for i in range(MIN_BARS - 1, len(day_df) - 12, stride):
                slot = day_df.index[i].strftime("%H:%M")
                baseline = slot_baseline.get(slot)
                rvol = (float(day_df["volume"].iloc[i]) / baseline) if baseline and baseline > 0 else None

                payload = {k: v[: i + 1] for k, v in full_day_payload.items()}
                mp = market_pressure_score(payload, rvol_tod=rvol)
                if not mp:
                    continue

                fwd_ret_6 = float(closes[i + 6] / closes[i] - 1)
                fwd_ret_12 = float(closes[i + 12] / closes[i] - 1)
                rows.append({
                    "symbol": symbol, "day": str(day.date()), "bar_time": day_df.index[i],
                    "score": mp["total"], "label": mp["label"],
                    "fwd_ret_30m": fwd_ret_6, "fwd_ret_60m": fwd_ret_12,
                })

    new_samples_df = pd.DataFrame(rows)
    out_path = ROOT / "backtest" / "pressure_samples.csv"

    # Accumulate across runs (same reasoning as intraday_backtest.py) instead
    # of overwriting -- dedup on (symbol, day, bar_time).
    if out_path.exists():
        existing_df = pd.read_csv(out_path, parse_dates=["bar_time"])
        combined = pd.concat([existing_df, new_samples_df], ignore_index=True)
        combined = combined.drop_duplicates(subset=["symbol", "day", "bar_time"], keep="last")
    else:
        combined = new_samples_df
    combined.to_csv(out_path, index=False)
    log.info("Wrote %d pressure samples (%d new this run) to %s", len(combined), len(new_samples_df), out_path)

    return {"samples_df": combined, "report": _build_report(combined)}


def _build_report(samples_df: pd.DataFrame) -> dict:
    if samples_df.empty:
        return {"error": "No samples produced -- check data fetch logs above."}

    report = {
        "total_samples": int(len(samples_df)),
        "correlation_score_vs_fwd_ret_60m": round(float(samples_df["score"].corr(samples_df["fwd_ret_60m"])), 4),
        "correlation_score_vs_fwd_ret_30m": round(float(samples_df["score"].corr(samples_df["fwd_ret_30m"])), 4),
        "note": "order_flow and sentiment components run in fallback/neutral mode here (no historical order-book or news data) -- see module docstring.",
        "buckets": [],
    }
    for lo, hi, label in BUCKETS:
        group = samples_df[(samples_df["score"] >= lo) & (samples_df["score"] < hi)]
        if group.empty:
            continue
        report["buckets"].append({
            "bucket": label,
            "samples": int(len(group)),
            "avg_fwd_ret_30m_pct": round(float(group["fwd_ret_30m"].mean()) * 100, 3),
            "avg_fwd_ret_60m_pct": round(float(group["fwd_ret_60m"].mean()) * 100, 3),
            "pct_positive_60m": round(float((group["fwd_ret_60m"] > 0).mean()), 3),
        })
    log.info("Market Pressure backtest report: %s", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe-limit", type=int, default=40)
    parser.add_argument("--stride", type=int, default=6)
    parser.add_argument("--all-stocks", action="store_true", help="Run the full NSE universe instead of the top --universe-limit liquid names.")
    args = parser.parse_args()
    result = run_pressure_backtest(universe_limit=args.universe_limit, stride=args.stride, all_stocks=args.all_stocks)
    print(result["report"])
