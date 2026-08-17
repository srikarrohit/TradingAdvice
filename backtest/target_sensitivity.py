"""Target-multiplier sensitivity study -- re-simulates the SAME real signals
already recorded in backtest/breakout_trades.csv (entry/stop are unchanged;
only the exit rule varies) against several target variants, so a change to
the live 1.5R target would be justified by measurement, not a guess. This is
tooling to TEST the review's time-dependent-target idea, not a hard-coded
adoption of it -- nothing here changes breakout_confirmation_signal.

Variants:
  A: 1.0x risk target
  B: 1.25x risk target
  C: 1.5x risk target (should closely reproduce the original recorded
     results -- a built-in sanity check on this script itself)
  D: partial exit -- 50% of the position at 1.0R, remainder's stop moved to
     breakeven (entry), then rides to end-of-day or the original wider stop

For every trade, re-fetches that symbol's 60-day 5-min bars (cached per
symbol, not per trade) and walks forward from the recorded entry_time bar by
bar -- same no-lookahead discipline as the main backtest, just testing a
different exit rule on an already-known entry.

Usage: python -m backtest.target_sensitivity
Writes backtest/target_sensitivity_report.json and prints a comparison
table (win rate, avg R, profit factor, expectancy, % EOD) per variant,
both overall and by entry-time bucket.
"""
import json

import pandas as pd

from backtest.intraday_backtest import ROUND_TRIP_COST_PCT, _entry_time_breakdown
from common.utils import ROOT, get_logger
from data.price_fetch import get_price_source

log = get_logger(__name__)

VARIANTS = ["A_1.0R", "B_1.25R", "C_1.5R", "D_partial_1R_then_BE"]


def _simulate_variant(entry: float, stop: float, day_df: pd.DataFrame, entry_idx: int, variant: str) -> dict:
    risk = entry - stop
    if risk <= 0:
        return None

    if variant == "D_partial_1R_then_BE":
        first_target = entry + 1.0 * risk
        half_exit_price, half_exit_idx = None, None
        for j in range(entry_idx + 1, len(day_df)):
            lo, hi = float(day_df["low"].iloc[j]), float(day_df["high"].iloc[j])
            if lo <= stop:
                # Stopped out before ever reaching 1R -- both halves exit at the original stop.
                return {"r_multiple": -1.0, "exit_reason": "stop"}
            if hi >= first_target:
                half_exit_price, half_exit_idx = first_target, j
                break
        if half_exit_price is None:
            # Never reached 1R -- whole position rides to EOD, no partial taken.
            exit_price = float(day_df["close"].iloc[-1])
            return {"r_multiple": (exit_price - entry) / risk, "exit_reason": "eod_close"}

        # Second half: stop moved to breakeven (entry), no fixed target -- rides to EOD or breakeven stop.
        second_exit_price, second_reason = None, "eod_close"
        for j in range(half_exit_idx + 1, len(day_df)):
            lo = float(day_df["low"].iloc[j])
            if lo <= entry:
                second_exit_price, second_reason = entry, "breakeven_stop"
                break
        if second_exit_price is None:
            second_exit_price = float(day_df["close"].iloc[-1])
        r_half1 = 1.0  # locked in at the 1R partial
        r_half2 = (second_exit_price - entry) / risk
        blended_r = 0.5 * r_half1 + 0.5 * r_half2
        return {"r_multiple": blended_r, "exit_reason": f"partial+{second_reason}"}

    multiplier = {"A_1.0R": 1.0, "B_1.25R": 1.25, "C_1.5R": 1.5}[variant]
    target = entry + multiplier * risk
    for j in range(entry_idx + 1, len(day_df)):
        lo, hi = float(day_df["low"].iloc[j]), float(day_df["high"].iloc[j])
        hit_stop, hit_target = lo <= stop, hi >= target
        if hit_stop and hit_target:
            return {"r_multiple": -1.0, "exit_reason": "stop"}
        if hit_stop:
            return {"r_multiple": -1.0, "exit_reason": "stop"}
        if hit_target:
            return {"r_multiple": multiplier, "exit_reason": "target"}
    exit_price = float(day_df["close"].iloc[-1])
    return {"r_multiple": (exit_price - entry) / risk, "exit_reason": "eod_close"}


def run_sensitivity(trades_path=None) -> dict:
    trades_path = trades_path or (ROOT / "backtest" / "breakout_trades.csv")
    trades = pd.read_csv(trades_path, parse_dates=["entry_time"])
    if trades.empty:
        return {"error": "No trades in breakout_trades.csv to re-simulate -- run backtest.intraday_backtest first."}

    symbols = sorted(trades["symbol"].unique())
    log.info("Re-fetching 60d bars for %d unique symbols to re-simulate exits", len(symbols))
    price_source = get_price_source()
    bars_by_symbol = price_source.get_intraday_ohlc(symbols, period="60d", interval="5m")

    results = {v: [] for v in VARIANTS}
    matched, skipped = 0, 0
    for _, row in trades.iterrows():
        full_df = bars_by_symbol.get(row["symbol"])
        if full_df is None or full_df.empty:
            skipped += 1
            continue
        day = pd.Timestamp(row["day"]).tz_localize(None)
        day_mask = full_df.index.tz_localize(None).normalize() == day if full_df.index.tz is not None else full_df.index.normalize() == day
        day_df = full_df[day_mask]
        if day_df.empty:
            skipped += 1
            continue

        entry_time = row["entry_time"]
        day_df_naive_idx = day_df.index.tz_localize(None) if day_df.index.tz is not None else day_df.index
        entry_time_naive = pd.Timestamp(entry_time).tz_localize(None) if pd.Timestamp(entry_time).tzinfo is not None else pd.Timestamp(entry_time)
        matches = day_df_naive_idx.get_indexer([entry_time_naive], method="nearest")
        if len(matches) == 0 or matches[0] == -1:
            skipped += 1
            continue
        entry_idx = int(matches[0])
        matched += 1

        for variant in VARIANTS:
            outcome = _simulate_variant(float(row["entry"]), float(row["stop"]), day_df, entry_idx, variant)
            if outcome:
                results[variant].append({
                    "symbol": row["symbol"], "day": row["day"], "entry_time": row["entry_time"],
                    "entry": row["entry"], "stop": row["stop"],
                    "r_multiple": outcome["r_multiple"], "exit_reason": outcome["exit_reason"],
                })
    log.info("Re-simulated %d trades across %d variants (%d skipped -- bars not found)", matched, len(VARIANTS), skipped)

    report = {}
    for variant, rows in results.items():
        df = pd.DataFrame(rows)
        if df.empty:
            report[variant] = {"trades": 0}
            continue
        wins = df[df["r_multiple"] > 0]
        losses = df[df["r_multiple"] <= 0]
        gross_win = wins["r_multiple"].sum()
        gross_loss = -losses["r_multiple"].sum()
        cost_in_r = (ROUND_TRIP_COST_PCT / 100 * df["entry"]) / (df["entry"] - df["stop"])
        net_r = df["r_multiple"] - cost_in_r
        report[variant] = {
            "trades": int(len(df)),
            "win_rate": round(float((df["r_multiple"] > 0).mean()), 3),
            "avg_r_multiple": round(float(df["r_multiple"].mean()), 3),
            "profit_factor": round(float(gross_win / gross_loss), 3) if gross_loss > 0 else (float("inf") if gross_win > 0 else 0.0),
            "net_avg_r_multiple": round(float(net_r.mean()), 3),
            "eod_close_pct": round(float(df["exit_reason"].str.contains("eod_close").mean()), 3),
            "by_entry_time": _entry_time_breakdown(df),
        }

    log.info("Target sensitivity report: %s", report)
    out_path = ROOT / "backtest" / "target_sensitivity_report.json"
    out_path.write_text(json.dumps(report, indent=2, default=str))
    return report


if __name__ == "__main__":
    result = run_sensitivity()
    print(result)
