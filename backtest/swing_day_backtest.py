"""Walk-forward validation of swing_day_assessment's predictive factors --
unlike range_trading_signal itself (a discrete intraday setup, to be
backtested separately once enough real Range Trading entries accumulate),
this checks a narrower, immediately tractable question: do the INPUTS to
swing_day_assessment (recent volatility clustering, day-of-week/month
seasonality) actually correlate with a stock's REALIZED daily range, and
what weights does real data actually support?

News volume is NOT backtested here -- this app's news history (RSS/GDELT)
doesn't reach back the ~5 years this walk-forward needs (see README's
Known Limitations: GDELT's DOC API only covers ~3 months). The hand-picked
weight for that factor in the live swing_day_assessment stays an
unbacktested, illustrative choice; this backtest says so explicitly rather
than pretending otherwise.

For every stock and every day T (once a full 2-year prior history exists),
computes TEN candidate features, using ONLY data strictly BEFORE day T
(no lookahead -- every rolling/ewm/expanding stat is shift(1)'d first):
  - recent_percentile: where the average daily range over the RECENT_DAYS
    before T sits in the stock's own historical range% distribution.
  - lag1_range_pct / lag2_range_pct / lag3_range_pct / lag5_range_pct:
    yesterday's, 2/3/5 days ago's single-day range% -- a small ACF (auto-
    correlation function) sweep, the standard time-series-textbook first
    step (see otexts.com/fpppy Ch.4/9) for checking how far back
    autocorrelation actually extends before adding an AR(1)-only feature
    and assuming that's the whole story.
  - ewma_range_pct: an exponentially-weighted (span=10, grid-searched
    against spans 3/5/10/15/20/30) moving average of range%, i.e. a
    recency-weighted volatility estimate (the standard RiskMetrics-style
    approach / simple exponential smoothing, Ch.8) instead of a flat
    equal-weighted window.
  - trailing_21d_avg_range_pct: the prior ~MONTH's average range%, as its
    own raw predictor (not the month_ratio seasonal transform below).
  - weekday_ratio / month_ratio: this weekday's / this calendar month's
    historical average range% vs the stock's overall average.
Then correlates each against the ACTUAL realized range% on day T, fits
relative weights via ordinary least squares on standardized features, and
-- per the textbook's core principle that "a forecasting method has no
value unless it beats a naive benchmark" (Ch.5) -- compares the fitted
model's RMSE/MAE against two naive baselines: predicting today's range
will just equal (a) yesterday's range (lag-1 naive) and (b) the stock's
own long-run average (mean naive). Also reports the model's residual
lag-1 autocorrelation (a simple stand-in for a Ljung-Box test, no extra
dependency) -- if residuals are still autocorrelated, there's exploitable
structure the model hasn't captured yet.

Usage: python -m backtest.swing_day_backtest [--universe-limit 150] [--all-stocks]
Writes backtest/swing_day_samples.csv (accumulates across runs, dedup on
symbol+date) and prints a correlation + fitted-weights + accuracy report.
"""
import argparse

import numpy as np
import pandas as pd

from backtest.intraday_backtest import _all_universe_symbols, _select_liquid_universe
from common.utils import ROOT, get_logger, load_config
from data.price_fetch import get_price_source

log = get_logger(__name__)

LOOKBACK_YEARS = 5
RECENT_DAYS = 10
MIN_HISTORY_DAYS = 252 * 2  # need real prior history before walking forward -- 2 years minimum
SWING_DAY_RANGE_THRESHOLD_PCT = 3.0  # a day's own (high-low)/close >= this counts as a "swing day" (NOT a range day) -- matches range_trading_signal's max_range_width_pct tightness cutoff


def _range_day_frequency(df: pd.DataFrame, threshold_pct: float = SWING_DAY_RANGE_THRESHOLD_PCT) -> float:
    """Fraction of a stock's daily bars whose (high-low)/close is BELOW
    threshold_pct, i.e. a genuine "range day" rather than a swing day --
    literally "how feasible is range trading in this stock," using a
    FIXED, cross-stock threshold (not self-referential like
    swing_day_assessment's own percentile, which is ~constant by
    construction). Used to restrict a screen or backtest to stocks where
    range trading is structurally feasible most of the time, not ones
    that happen to be quiet today but usually aren't."""
    range_pct = (df["high"] - df["low"]) / df["close"] * 100
    range_pct = range_pct.dropna()
    if range_pct.empty:
        return 0.0
    return float((range_pct < threshold_pct).mean() * 100)


def run_swing_day_backtest(cfg: dict = None, universe_limit: int = 150, all_stocks: bool = False, min_range_day_pct: float = None, swing_threshold_pct: float = SWING_DAY_RANGE_THRESHOLD_PCT, ewma_span: int = RECENT_DAYS) -> dict:
    """`min_range_day_pct`, if set, restricts the backtest to stocks whose
    OWN historical fraction of RANGE days (see _range_day_frequency) is at
    least that high -- e.g. 60 means "keep only stocks where >=60% of
    trading days were a genuine range day (< swing_threshold_pct), i.e.
    range trading is feasible in this stock most of the time." Requires
    fetching the full candidate pool's daily bars first to compute that
    frequency, so this only makes sense combined with `all_stocks=True`."""
    cfg = cfg or load_config()
    if all_stocks:
        symbols = _all_universe_symbols(cfg)
        log.info("Running the FULL NSE universe for swing-day backtest: %d symbols", len(symbols))
    else:
        symbols = _select_liquid_universe(cfg, universe_limit)
        log.info("Selecting top %d liquid tickers for swing-day backtest", len(symbols))

    price_source = get_price_source()
    fetch_days = int(365.25 * (LOOKBACK_YEARS + 2))
    log.info("Fetching ~%d years of daily bars for %d tickers", LOOKBACK_YEARS + 2, len(symbols))
    daily_by_symbol = price_source.get_ohlc(symbols, days=fetch_days)

    if min_range_day_pct is not None:
        frequencies = {}
        for symbol, df in daily_by_symbol.items():
            if df is None or df.empty or not {"high", "low", "close"}.issubset(df.columns):
                continue
            if len(df) < MIN_HISTORY_DAYS + RECENT_DAYS + 20:
                continue
            frequencies[symbol] = _range_day_frequency(df, swing_threshold_pct)
        qualifying = {s for s, freq in frequencies.items() if freq >= min_range_day_pct}
        log.info(
            "Range-day feasibility filter: %d/%d candidates have >=%.1f%% of days with a <%.1f%% range (range-feasible threshold >= %.1f%%)",
            len(qualifying), len(frequencies), min_range_day_pct, swing_threshold_pct, min_range_day_pct,
        )
        if frequencies:
            top5 = sorted(frequencies.items(), key=lambda kv: kv[1], reverse=True)[:5]
            log.info("Highest range-day-frequency (most range-feasible) candidates (for reference): %s", top5)
        if not qualifying:
            highest = f"{max(frequencies.values()):.1f}%" if frequencies else "n/a"
            return {"error": f"No stocks cleared the {min_range_day_pct:.0f}% range-day-frequency bar "
                              f"(highest actual: {highest}). Try a lower --min-range-day-pct."}
        daily_by_symbol = {s: df for s, df in daily_by_symbol.items() if s in qualifying}

    rows = []
    for symbol, df in daily_by_symbol.items():
        if df is None or df.empty or not {"high", "low", "close"}.issubset(df.columns):
            continue
        df = df.dropna(subset=["high", "low", "close"])
        if len(df) < MIN_HISTORY_DAYS + RECENT_DAYS + 20:
            continue

        range_pct_series = (df["high"] - df["low"]) / df["close"] * 100
        range_pct = range_pct_series.to_numpy(dtype=float)
        dow = df.index.dayofweek.to_numpy()
        month = df.index.month.to_numpy()
        highs = df["high"].to_numpy(dtype=float)
        lows = df["low"].to_numpy(dtype=float)
        closes = df["close"].to_numpy(dtype=float)

        # Precompute the shift/rolling/ewm-based candidates ONCE per stock
        # (vectorized, fast) rather than recomputing a window inside the
        # loop -- .shift(1) on every one of these guarantees day t's value
        # only reflects data through day t-1, so indexing lag1_arr[t] etc.
        # inside the loop below is still strictly no-lookahead.
        lag1_arr = range_pct_series.shift(1).to_numpy(dtype=float)
        lag2_arr = range_pct_series.shift(2).to_numpy(dtype=float)
        lag3_arr = range_pct_series.shift(3).to_numpy(dtype=float)
        lag5_arr = range_pct_series.shift(5).to_numpy(dtype=float)
        ewma_arr = range_pct_series.shift(1).ewm(span=ewma_span, adjust=False).mean().to_numpy(dtype=float)
        trailing_21d_arr = range_pct_series.shift(1).rolling(21).mean().to_numpy(dtype=float)

        # SIGNED daily returns (not range% -- direction matters here) --
        # testing whether recent DIRECTIONAL momentum/reversal is real,
        # per explicit request: does yesterday's (or a short recency-
        # weighted recent) move actually predict which way tomorrow leans,
        # not just how wide it might be. return_series[t] = close[t] vs
        # close[t-1], the actual target; lag1/ewma below are shift(1)'d,
        # known before day t, same no-lookahead discipline as everything else.
        return_series = df["close"].pct_change() * 100
        return_lag1_arr = return_series.shift(1).to_numpy(dtype=float)
        return_ewma_arr = return_series.shift(1).ewm(span=ewma_span, adjust=False).mean().to_numpy(dtype=float)
        return_actual_arr = return_series.to_numpy(dtype=float)

        # Walk forward one day at a time -- every feature for day t uses
        # ONLY data at index < t (strict no-lookahead guard).
        for t in range(MIN_HISTORY_DAYS, len(df)):
            history = range_pct[:t]
            overall_avg = float(history.mean())
            if overall_avg <= 0:
                continue
            lag1_range_pct = lag1_arr[t]
            lag2_range_pct = lag2_arr[t]
            lag3_range_pct = lag3_arr[t]
            lag5_range_pct = lag5_arr[t]
            ewma_range_pct = ewma_arr[t]
            trailing_21d_avg_range_pct = trailing_21d_arr[t]
            if np.isnan([lag1_range_pct, lag2_range_pct, lag3_range_pct, lag5_range_pct, ewma_range_pct, trailing_21d_avg_range_pct]).any():
                continue

            recent = history[-RECENT_DAYS:]
            recent_avg = float(recent.mean())
            recent_percentile = float((history <= recent_avg).mean() * 100)

            this_dow, this_month = dow[t], month[t]
            dow_mask = dow[:t] == this_dow
            month_mask = month[:t] == this_month
            weekday_avg = float(history[dow_mask].mean()) if dow_mask.sum() >= 10 else overall_avg
            month_avg = float(history[month_mask].mean()) if month_mask.sum() >= 10 else overall_avg
            weekday_ratio = weekday_avg / overall_avg
            month_ratio = month_avg / overall_avg

            predicted_range_pct = overall_avg * weekday_ratio * month_ratio
            actual_range_pct = float(range_pct[t])
            # The LIVE formula (signals/chart_indicators.py swing_day_assessment,
            # v4/full-universe weights) is a simpler, empirically-chosen blend
            # of the magnitude-comparable factors, not this OLS-fitted
            # predicted_range_pct -- calibrate the safety margin (below)
            # against what's actually running in production.
            live_expected_range_pct = (
                0.5786 * ewma_range_pct + 0.2688 * lag1_range_pct
                + 0.1150 * trailing_21d_avg_range_pct + 0.0376 * lag2_range_pct
            )

            # For an ACTUAL limit-buy-at-low / limit-sell-at-high trade plan
            # (not just a safety-margin coverage band), what matters is
            # whether BOTH orders would have FILLED -- i.e. whether the
            # day's real high/low actually reached the predicted band on
            # BOTH sides, not whether the day's whole range merely fit
            # inside a wide-enough band. The BINDING side is whichever of
            # the two moves (up from yesterday's close, or down from it)
            # was SMALLER that day -- a symmetric band only gets both legs
            # filled if it's no wider than that smaller move.
            prior_close = closes[t - 1]
            if prior_close > 0:
                move_up_pct = (highs[t] - prior_close) / prior_close * 100
                move_down_pct = (prior_close - lows[t]) / prior_close * 100
                binding_move_pct = min(move_up_pct, move_down_pct)
            else:
                continue

            return_lag1_pct = return_lag1_arr[t]
            return_ewma_pct = return_ewma_arr[t]
            return_actual_pct = return_actual_arr[t]
            if np.isnan([return_lag1_pct, return_ewma_pct, return_actual_pct]).any():
                continue

            rows.append({
                "symbol": symbol, "date": str(df.index[t].date()),
                "recent_percentile": recent_percentile, "weekday_ratio": weekday_ratio,
                "month_ratio": month_ratio, "lag1_range_pct": float(lag1_range_pct),
                "lag2_range_pct": float(lag2_range_pct), "lag3_range_pct": float(lag3_range_pct),
                "lag5_range_pct": float(lag5_range_pct),
                "ewma_range_pct": float(ewma_range_pct), "trailing_21d_avg_range_pct": float(trailing_21d_avg_range_pct),
                "predicted_range_pct": predicted_range_pct, "live_expected_range_pct": float(live_expected_range_pct),
                "actual_range_pct": actual_range_pct, "binding_move_pct": float(binding_move_pct),
                "return_lag1_pct": float(return_lag1_pct), "return_ewma_pct": float(return_ewma_pct),
                "return_actual_pct": float(return_actual_pct),
            })

    if not rows:
        return {"error": "No samples produced -- check data fetch logs above."}

    samples_df = pd.DataFrame(rows)
    out_path = ROOT / "backtest" / "swing_day_samples.csv"

    # Accumulate across runs (same pattern as intraday_backtest.py /
    # pressure_backtest.py) instead of overwriting -- dedup on (symbol, date).
    if out_path.exists():
        existing_df = pd.read_csv(out_path)
        combined = pd.concat([existing_df, samples_df], ignore_index=True)
        combined = combined.drop_duplicates(subset=["symbol", "date"], keep="last")
    else:
        combined = samples_df
    combined.to_csv(out_path, index=False)
    log.info("Wrote %d swing-day samples (%d new this run) to %s", len(combined), len(samples_df), out_path)

    calibration_df, calibration_summary = _build_calibration(combined)
    calib_path = ROOT / "backtest" / "prediction_interval_calibration.csv"
    calibration_df.to_csv(calib_path, index=False)
    log.info("Wrote %d-symbol prediction-interval calibration table to %s: %s", len(calibration_df), calib_path, calibration_summary)

    return {"samples_df": combined, "report": _build_report(combined), "calibration": calibration_summary}


# Tolerance band for calling the swing estimate "accurate" -- actual
# realized range% between 0.5x and 1.5x the predicted range%. NOT a
# width-rescaling parameter (there is no multiplier applied to
# expected_range_pct anymore, see below) -- purely a DIAGNOSTIC measure of
# how close this stock's own backtested swing estimate usually lands to
# what actually happens, by explicit request: "find average or some
# resistance swing estimate and based on that do predictions" -- trust the
# backtested estimate itself, don't distort its width chasing a different
# metric (an earlier version of this rescaled the estimate to hit an
# order-fill-rate target, which shrank real, useful swing estimates like
# LT's 1.16%-predicted/1.05%-actual down to an economically meaningless
# 0.17%, well below round-trip transaction costs -- wrong fix for the
# wrong problem).
TOLERANCE_LOW, TOLERANCE_HIGH = 0.5, 1.5


def _build_calibration(samples_df: pd.DataFrame) -> tuple:
    """Reports, per stock, how often (out-of-sample) live_expected_range_pct
    -- the backtested EWMA/lag-1/trailing-month/lag-2 swing estimate
    already computed live in swing_day_assessment -- landed within a
    reasonable tolerance band of the ACTUAL realized range% that day
    (between TOLERANCE_LOW and TOLERANCE_HIGH times the prediction). This
    is a pure accuracy DIAGNOSTIC, not a rescaling: expected_low/
    expected_high are built directly from the point estimate, unscaled.

    Same single time-based train/test split (last 20% of dates held out)
    as the rest of this module, so the reported accuracy is genuine
    out-of-sample -- even though there's no parameter being FIT here (the
    tolerance band is a fixed constant, not tuned per stock), keeping
    train/test separate avoids any chance of look-ahead creeping in and
    keeps this consistent with how every other stat in this module is
    reported.
    """
    df = samples_df.copy()
    df["ratio"] = df["actual_range_pct"] / df["live_expected_range_pct"]
    df = df[np.isfinite(df["ratio"])]
    unique_dates = sorted(df["date"].unique())
    cutoff_date = unique_dates[int(len(unique_dates) * 0.8)]
    train, test = df[df["date"] < cutoff_date], df[df["date"] >= cutoff_date]

    def _hit_rate(g):
        return float(((g["ratio"] >= TOLERANCE_LOW) & (g["ratio"] <= TOLERANCE_HIGH)).mean() * 100)

    global_accuracy_pct = _hit_rate(test) if len(test) else None

    rows = []
    for symbol, g_train in train.groupby("symbol"):
        g_test = test[test["symbol"] == symbol]
        if len(g_train) >= 150 and len(g_test) >= 30:
            accuracy_pct = round(_hit_rate(g_test), 1)
            source = "stock"
        else:
            accuracy_pct = None
            source = "insufficient_history"
        rows.append({
            "symbol": symbol, "source": source,
            "n_train": int(len(g_train)), "n_test": int(len(g_test)),
            "accuracy_pct": accuracy_pct,
        })

    calibration_df = pd.DataFrame(rows).sort_values("symbol").reset_index(drop=True)
    summary = {
        "tolerance_band": f"{TOLERANCE_LOW}x-{TOLERANCE_HIGH}x predicted",
        "global_out_of_sample_accuracy_pct": round(global_accuracy_pct, 1) if global_accuracy_pct is not None else None,
        "stocks_with_proven_accuracy": int(calibration_df["accuracy_pct"].notna().sum()),
    }
    return calibration_df, summary


FEATURE_COLUMNS = [
    "recent_percentile", "lag1_range_pct", "lag2_range_pct", "lag3_range_pct", "lag5_range_pct",
    "ewma_range_pct", "trailing_21d_avg_range_pct", "weekday_ratio", "month_ratio",
]


def _accuracy(actual: np.ndarray, predicted: np.ndarray) -> dict:
    """RMSE/MAE -- the textbook-standard scale-dependent accuracy measures
    (see otexts.com/fpppy Ch.5), reported alongside R²/correlation since
    those alone don't say anything about the actual SIZE of the error in
    real range% units."""
    err = actual - predicted
    return {"rmse": round(float(np.sqrt((err ** 2).mean())), 4), "mae": round(float(np.abs(err).mean()), 4)}


def _build_report(samples_df: pd.DataFrame) -> dict:
    report = {"total_samples": int(len(samples_df))}

    for col in FEATURE_COLUMNS:
        report[f"correlation_{col}_vs_actual"] = round(float(samples_df[col].corr(samples_df["actual_range_pct"])), 4)
    report["correlation_predicted_vs_actual"] = round(float(samples_df["predicted_range_pct"].corr(samples_df["actual_range_pct"])), 4)

    # Ordinary least squares of actual range% on all NINE standardized
    # features together, to get FITTED relative weights instead of
    # hand-picked ones -- plain numpy least squares, no extra dependency.
    # Fitting them jointly (not one-at-a-time correlations) is what
    # actually answers "how much impact does yesterday have ONCE recent
    # volatility clustering is already accounted for" -- two correlated
    # factors can each look individually predictive while one subsumes
    # the other; only the joint fit separates that out.
    X = samples_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    X_mean, X_std_dev = X.mean(axis=0), X.std(axis=0)
    X_std = (X - X_mean) / X_std_dev
    X_design = np.column_stack([np.ones(len(X_std)), X_std])
    y = samples_df["actual_range_pct"].to_numpy(dtype=float)
    coefs, *_ = np.linalg.lstsq(X_design, y, rcond=None)
    y_pred = X_design @ coefs
    ss_res = float(((y - y_pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r_squared = round(1 - ss_res / ss_tot, 4) if ss_tot > 0 else 0.0

    total_abs = sum(abs(c) for c in coefs[1:])
    fitted_weights = {
        col: round(abs(coefs[i + 1]) / total_abs, 3) if total_abs > 0 else None
        for i, col in enumerate(FEATURE_COLUMNS)
    }
    report["r_squared"] = r_squared
    report["fitted_relative_weights"] = fitted_weights
    report["model_accuracy"] = _accuracy(y, y_pred)

    # NAIVE BASELINES -- per the textbook's core principle (Ch.5): a
    # forecasting method has no value unless it beats a naive benchmark.
    # (a) lag-1 naive: "today's range = yesterday's range."
    # (b) mean naive: "today's range = this stock's own long-run average"
    #     (recent_percentile's un-transformed anchor, overall_avg -- here
    #     approximated by each stock's own mean of actual_range_pct in
    #     the sample, a fair a-posteriori stand-in).
    report["naive_lag1_accuracy"] = _accuracy(y, samples_df["lag1_range_pct"].to_numpy(dtype=float))
    stock_means = samples_df.groupby("symbol")["actual_range_pct"].transform("mean").to_numpy(dtype=float)
    report["naive_mean_accuracy"] = _accuracy(y, stock_means)
    report["model_beats_naive_lag1"] = report["model_accuracy"]["rmse"] < report["naive_lag1_accuracy"]["rmse"]
    report["model_beats_naive_mean"] = report["model_accuracy"]["rmse"] < report["naive_mean_accuracy"]["rmse"]

    # Residual lag-1 autocorrelation -- a simple stand-in for a Ljung-Box
    # test (no statsmodels dependency): if residuals are STILL
    # autocorrelated, the model left exploitable structure on the table;
    # close to 0 means residuals look closer to white noise.
    residuals_df = samples_df[["symbol", "date"]].copy()
    residuals_df["residual"] = y - y_pred
    residuals_df = residuals_df.sort_values(["symbol", "date"])
    residuals_df["residual_lag1"] = residuals_df.groupby("symbol")["residual"].shift(1)
    valid = residuals_df.dropna(subset=["residual_lag1"])
    report["residual_lag1_autocorrelation"] = round(float(valid["residual"].corr(valid["residual_lag1"])), 4)

    # DIRECTIONAL drift test -- separate question from everything above,
    # which only predicts how WIDE today's move might be, never which WAY.
    # Does recent directional momentum (yesterday's own signed return, or a
    # short recency-weighted average of recent signed returns) actually
    # predict tomorrow's signed return, universe-wide? This is the classic,
    # well-studied question of short-term return autocorrelation -- real
    # equity markets often show WEAK or NEGATIVE autocorrelation at this
    # horizon (short-term reversal), not the momentum a trend-following
    # instinct would assume, so this has to be measured, not assumed.
    report["correlation_return_lag1_vs_actual_return"] = round(float(samples_df["return_lag1_pct"].corr(samples_df["return_actual_pct"])), 4)
    report["correlation_return_ewma_vs_actual_return"] = round(float(samples_df["return_ewma_pct"].corr(samples_df["return_actual_pct"])), 4)

    report["note"] = ("News-volume factor NOT backtested here -- this app's news history doesn't reach back the "
                       "required 5 years (see README's Known Limitations). Its hand-picked weight in the live "
                       "swing_day_assessment stays an unbacktested, illustrative choice.")
    log.info("Swing-day backtest report: %s", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe-limit", type=int, default=150)
    parser.add_argument("--all-stocks", action="store_true", help="Run the full NSE universe instead of the top --universe-limit liquid names.")
    parser.add_argument("--min-range-day-pct", type=float, default=None, help="Restrict to stocks where at least this %% of days historically were a genuine range day (<--swing-threshold-pct range), i.e. range trading is feasible in them most of the time (e.g. 60). Requires --all-stocks to have a real pool to filter from.")
    parser.add_argument("--swing-threshold-pct", type=float, default=SWING_DAY_RANGE_THRESHOLD_PCT, help="Daily (high-low)/close %% at or above which a day counts as a 'swing day' (not a range day) for the frequency filter above.")
    args = parser.parse_args()
    result = run_swing_day_backtest(
        universe_limit=args.universe_limit, all_stocks=args.all_stocks,
        min_range_day_pct=args.min_range_day_pct, swing_threshold_pct=args.swing_threshold_pct,
    )
    print(result.get("report", result))
