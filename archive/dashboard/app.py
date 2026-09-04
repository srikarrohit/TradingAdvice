"""Minimal local dashboard: today's ranked picks + score breakdown, and the
backtest equity curve / metrics. Reads whatever CSVs the pipeline already
writes -- no separate data layer.

Every research/screening page (picks, charts, breakouts, backtests, How It
Works, etc.) is public -- no login needed, by design, so it can be shared
freely. Only /portfolio and its /portfolio/* actions stay behind HTTP Basic
Auth, since personal holdings are keyed by the Basic Auth username (see
signals/portfolio.py) -- that's the one place actual per-user financial
data lives, everything else is the same screening output for everyone.

Multiple users: set DASHBOARD_USERS="user1:pass1,user2:pass2,..." (takes
priority). Falls back to the single DASHBOARD_USER/DASHBOARD_PASSWORD pair
for backward compatibility."""
import json
import math
import os
import secrets
import sys
from functools import wraps
from pathlib import Path

import pandas as pd
from flask import Flask, Response, jsonify, render_template, request

ROOT = Path(__file__).resolve().parent.parent.parent  # archive/dashboard/app.py -> repo root (moved one level deeper, see archive/README.md)
sys.path.insert(0, str(ROOT))  # run as `python archive/dashboard/app.py` -- project root isn't on sys.path by default,
                                # needed for the `from signals...` imports in the portfolio routes below.
app = Flask(__name__)

from common.utils import get_logger  # noqa: E402 -- after sys.path fix above

log = get_logger(__name__)


def _load_users() -> dict:
    raw = os.environ.get("DASHBOARD_USERS")
    if raw:
        users = {}
        for pair in raw.split(","):
            if ":" in pair:
                user, pw = pair.split(":", 1)
                users[user.strip()] = pw.strip()
        return users
    single_user = os.environ.get("DASHBOARD_USER", "admin")
    single_pw = os.environ.get("DASHBOARD_PASSWORD")
    return {single_user: single_pw} if single_pw else {}


DASHBOARD_USERS = _load_users()


def _check_auth(username, password):
    expected = DASHBOARD_USERS.get(username)
    if not expected:
        return False
    return secrets.compare_digest(password, expected)


def require_auth(f):
    @wraps(f)
    def wrapped(*args, **kwargs):
        auth = request.authorization
        if not auth or not _check_auth(auth.username, auth.password):
            return Response(
                "Auth required", 401, {"WWW-Authenticate": 'Basic realm="Trade Market Dashboard"'}
            )
        return f(*args, **kwargs)

    return wrapped


def latest_picks_file():
    out_dir = ROOT / "output"
    files = sorted(out_dir.glob("*_picks.csv")) if out_dir.exists() else []
    return files[-1] if files else None


def latest_intraday_file():
    out_dir = ROOT / "output"
    files = sorted(out_dir.glob("*_intraday.csv")) if out_dir.exists() else []
    return files[-1] if files else None


def latest_file(pattern):
    out_dir = ROOT / "output"
    files = sorted(out_dir.glob(pattern)) if out_dir.exists() else []
    return files[-1] if files else None


def _intensity_level(avg_abs_move_pct: float, thresholds: tuple) -> str:
    """Maps an average-absolute-move percentage to a 4-level label.
    `thresholds` = (quiet->normal, normal->active, active->high) cutoffs,
    scaled differently for a 5-day window vs a single session by the caller."""
    low, mid, high = thresholds
    if avg_abs_move_pct < low:
        return "Quiet"
    if avg_abs_move_pct < mid:
        return "Normal"
    if avg_abs_move_pct < high:
        return "Active"
    return "High / volatile"


def _records(df):
    """to_dict(orient='records'), but NaN -> None first so Jinja's `{% if
    r.field %}` treats a missing value as falsy. Casting to object dtype
    FIRST is required: assigning None into a float64 column gets silently
    coerced back to NaN by pandas to preserve the dtype, and bool(nan) is
    True in Python -- so without the cast, both the None-conversion and the
    truthiness check would silently fail."""
    return df.astype(object).where(pd.notnull(df), None).to_dict(orient="records")


def _bull_bear(records):
    """Splits score-ranked records (positive score = bullish, negative =
    bearish) into two lists, each ordered strongest-signal-first."""
    bulls = [r for r in records if r["score"] > 0]
    bears = [r for r in records if r["score"] < 0][::-1]  # most-bearish last -> most-bearish first
    return bulls, bears


@app.route("/")
def index():
    picks_file = latest_picks_file()
    if not picks_file:
        return render_template("index.html", has_data=False)

    df = pd.read_csv(picks_file)
    n = request.args.get("n", default=20, type=int)
    n = max(5, min(n, len(df)))
    df = df.head(n)

    chart_data = {
        "symbols": df["symbol"].tolist(),
        "composite": df["composite_score"].round(3).tolist(),
        "technical": df["technical_score"].round(3).tolist(),
        "sentiment": df["sentiment_score"].round(3).tolist(),
        "bulk_block": df["bulk_block_score"].round(3).tolist(),
        "opening_range": df["opening_range_score"].round(3).tolist() if "opening_range_score" in df else [0] * len(df),
    }

    intraday_file = latest_intraday_file()
    idf = pd.DataFrame()
    if intraday_file:
        idf = pd.read_csv(intraday_file).head(n)

    # Overlay the swing/intraday verdict frameworks (signals/chart_indicators.py)
    # on top of today's picks -- cheap here because it's only the ~n+n symbols
    # already selected by the composite score, not the full universe, so a
    # single OHLC batch fetch is fast enough to do on every page load.
    rows = _records(df)
    intraday_rows = _records(idf)
    symbols = sorted(set(df["symbol"]) | set(idf["symbol"] if not idf.empty else []))
    if symbols:
        from data.price_fetch import get_price_source
        from signals.chart_indicators import compute_chart_payload, intraday_verdict, swing_trade_verdict

        try:
            ohlc = get_price_source().get_ohlc(symbols, days=252)
        except Exception as e:
            log.warning("Home-page verdict OHLC fetch failed (non-fatal, skipping verdicts): %s", e)
            ohlc = {}

        for row in rows:
            sym_df = ohlc.get(row["symbol"])
            if sym_df is None or sym_df.empty or len(sym_df) < 60:
                continue
            payload = compute_chart_payload(sym_df)
            v = swing_trade_verdict(payload, target_price=row.get("target_price"), stop_loss_price=row.get("stop_loss_price"))
            row["swing_verdict"] = v["verdict"]
            row["swing_css"] = v["css"]
            row["swing_passed"] = v["passed"]
            row["swing_total"] = v["total"]
            row["holding_period"] = "5-10 trading days*" if v["verdict"] == "BUY" else None
            row["sell_triggers"] = [t["label"] for t in v["sell_triggers"]]

        for row in intraday_rows:
            sym_df = ohlc.get(row["symbol"])
            if sym_df is None or sym_df.empty or len(sym_df) < 20:
                continue
            payload = compute_chart_payload(sym_df)
            iv = intraday_verdict(payload, buy_pct=row.get("buy_pct"), sell_pct=row.get("sell_pct"))
            row["intraday_verdict_label"] = iv["label"]
            row["intraday_verdict_css"] = iv["css"]

    # Pure-technical indicator rankings (signals/chart_indicators.py, written
    # by run_daily.py) -- deliberately separate from the composite `rows`
    # table above: no ML, no sentiment/news, no institutional flow, just
    # price/volume/trend indicators. Already sorted best-to-worst by score.
    indicator_swing_bulls = indicator_swing_bears = []
    indicator_swing_file = latest_file("*_swing_indicators.csv")
    if indicator_swing_file:
        indicator_swing_bulls, indicator_swing_bears = _bull_bear(_records(pd.read_csv(indicator_swing_file)))

    indicator_intraday_bulls = indicator_intraday_bears = []
    indicator_intraday_bulls_under100 = indicator_intraday_bears_under100 = []
    indicator_intraday_file = latest_file("*_intraday_indicators.csv")
    if indicator_intraday_file:
        idf_ind = pd.read_csv(indicator_intraday_file)
        indicator_intraday_bulls, indicator_intraday_bears = _bull_bear(_records(idf_ind))
        indicator_intraday_bulls_under100, indicator_intraday_bears_under100 = _bull_bear(_records(idf_ind[idf_ind["last_price"] < 100]))

    pressure_top = []
    pressure_file = latest_file("*_market_pressure.csv")
    if pressure_file:
        pressure_top = _records(pd.read_csv(pressure_file).head(10))  # top 10 only, by request

    # Live ticker overlay for those same top-10 names -- small, fixed watchlist
    # (same lightweight pattern as the Herd page's live leaderboard), so this
    # never touches the polled 5-min data waiting on the next cron cycle.
    # Mid-spike detection itself lives on its own page (/live-spikes).
    if pressure_top:
        try:
            from data.kite_stream import get_live_quote, unsubscribe_idle, watch_pulse_leaders

            unsubscribe_idle()
            watching = watch_pulse_leaders([r["symbol"] for r in pressure_top])
            for row in pressure_top:
                if row["symbol"] in watching:
                    live = get_live_quote(row["symbol"])
                    if live:
                        row["live_price"] = live["price"]
                        row["live_volume"] = live["cumulative_volume"]
                        row["live_age_seconds"] = live["last_tick_age_seconds"]
        except Exception as e:
            log.warning("Live ticker overlay unavailable on home page (non-fatal): %s", e)

    breakouts = []
    breakouts_file = latest_file("*_breakouts.csv")
    if breakouts_file:
        breakouts = _records(pd.read_csv(breakouts_file))

    return render_template(
        "index.html",
        has_data=True,
        run_date=picks_file.stem.replace("_picks", ""),
        n=n,
        rows=rows,
        intraday_rows=intraday_rows,
        indicator_swing_bulls=indicator_swing_bulls,
        indicator_swing_bears=indicator_swing_bears,
        indicator_intraday_bulls=indicator_intraday_bulls,
        indicator_intraday_bears=indicator_intraday_bears,
        indicator_intraday_bulls_under100=indicator_intraday_bulls_under100,
        indicator_intraday_bears_under100=indicator_intraday_bears_under100,
        pressure_top=pressure_top,
        breakouts=breakouts,
        chart_json=json.dumps(chart_data),
    )


@app.route("/backtest")
def backtest():
    feat_path = ROOT / "backtest" / "feature_history.csv"
    if not feat_path.exists():
        return render_template("backtest.html", has_data=False)

    df = pd.read_csv(feat_path, parse_dates=["date"])
    top_n = 20
    daily = []
    for day, group in df.groupby("date"):
        top = group.sort_values("composite_score", ascending=False).head(top_n).dropna(subset=["fwd_5d_return"])
        if not top.empty:
            daily.append({"date": day.strftime("%Y-%m-%d"), "avg_return": float(top["fwd_5d_return"].mean())})

    daily_df = pd.DataFrame(daily)
    equity_curve = []
    metrics = {}
    if not daily_df.empty:
        # daily_df holds overlapping 5-day forward returns (one row per trading
        # day) -- compounding those directly overstates returns ~5x since each
        # 5-day move is counted on every day inside its window. Sample every
        # 5th row for the equity curve so each period is independent.
        non_overlap = daily_df.iloc[::5].reset_index(drop=True)
        non_overlap["cum"] = (1 + non_overlap["avg_return"]).cumprod()
        equity_curve = {"dates": non_overlap["date"].tolist(), "cum_return": (non_overlap["cum"] - 1).round(4).tolist()}
        metrics = {
            "trading_days": len(daily_df),
            "hit_rate": round(float((daily_df["avg_return"] > 0).mean()), 3),
            "avg_return": round(float(daily_df["avg_return"].mean()), 4),
            "final_return": round(float(non_overlap["cum"].iloc[-1] - 1), 4) if not non_overlap.empty else 0.0,
        }

    return render_template(
        "backtest.html",
        has_data=not daily_df.empty,
        metrics=metrics,
        chart_json=json.dumps(equity_curve),
    )


@app.route("/backtest/intraday")
def backtest_intraday():
    """Walk-forward simulation of breakout_confirmation_signal against real
    historical 5-min bars (see backtest/intraday_backtest.py) -- answers
    whether Confirmed Breakouts actually makes money, broken down by verdict
    (STRONG BUY vs REVERSAL BUY (high risk))."""
    trades_path = ROOT / "backtest" / "breakout_trades.csv"
    if not trades_path.exists():
        return render_template("backtest_intraday.html", has_data=False)

    from backtest.intraday_backtest import _build_report
    df = pd.read_csv(trades_path, parse_dates=["entry_time", "exit_time"])
    report = _build_report(df)
    return render_template(
        "backtest_intraday.html",
        has_data=not df.empty,
        report=report,
        trade_count=len(df),
    )


@app.route("/backtest/pressure")
def backtest_pressure():
    """Walk-forward validation of market_pressure_score -- does a higher
    score actually predict a better forward return (see
    backtest/pressure_backtest.py), not a discrete trade simulation like
    /backtest/intraday since Market Pressure isn't a trade trigger."""
    samples_path = ROOT / "backtest" / "pressure_samples.csv"
    if not samples_path.exists():
        return render_template("backtest_pressure.html", has_data=False)

    from backtest.pressure_backtest import _build_report
    df = pd.read_csv(samples_path)
    report = _build_report(df)
    return render_template(
        "backtest_pressure.html",
        has_data=not df.empty,
        report=report,
    )


@app.route("/how-it-works")
def how_it_works():
    """Plain-English, flow-arrow walkthrough of every dashboard table/page --
    what feeds into it and what its verdict means. Separate from any single
    stock's own checklist (see /chart/<symbol>); this page explains the
    system in general, not one specific call."""
    return render_template("how_it_works.html")


def _prev_day_avg_rate_lookup() -> tuple:
    """({symbol: time_of_day_avg_volume_per_sec}, {symbol: time_of_day_std_volume_per_sec})
    from the daily-precomputed volume-intensity CSV -- the fallback (or
    blend-in, once today has its own data too -- see get_spike_signal's
    "predict based on both" pooling) noise-band mean/std get_spike_signal
    uses whenever today's own session doesn't have enough tick history to
    average reliably on its own yet (early in the day, or shortly after a
    service restart at ANY time of day). Matched to whatever time of day
    the CSV was last precomputed at (see compute_time_of_day_avg_rate), not
    fixed to market open -- using an opening-hour average as a stand-in at,
    say, 1pm would flag ordinary midday trading as a "spike" just for not
    looking like the opening rush."""
    vi_file = latest_file("*_volume_intensity.csv")
    if not vi_file:
        return {}, {}
    vidf = pd.read_csv(vi_file)
    if vidf.empty or "time_of_day_avg_volume_per_sec" not in vidf.columns:
        return {}, {}
    mean_df = vidf.dropna(subset=["time_of_day_avg_volume_per_sec"])
    means = dict(zip(mean_df["symbol"], mean_df["time_of_day_avg_volume_per_sec"]))
    stds = {}
    if "time_of_day_std_volume_per_sec" in vidf.columns:
        std_df = vidf.dropna(subset=["time_of_day_std_volume_per_sec"])
        stds = dict(zip(std_df["symbol"], std_df["time_of_day_std_volume_per_sec"]))
    return means, stds


@app.route("/api/live-triggers")
def api_live_triggers():
    """Fast JSON poll target for the Herd/live-spikes pages' live cards --
    a full page reload every 30-60s can't feel "live"; this lets the
    browser poll every 1-2s and patch just the numbers in place.
    Deliberately does NOT re-derive the watchlist (that's still the polled
    leaderboard's job, refreshed on normal page loads) -- just recomputes
    the live signals against whatever's currently pinned, which is cheap
    (in-memory tick buffer reads only, no I/O other than the small
    once-per-request prev-day-average CSV lookup)."""
    try:
        from data.kite_stream import get_accumulation_signal, get_dip_reversal_signal, get_pinned_symbols, get_spike_reversal_signal, get_spike_signal
    except Exception as e:
        return jsonify({"error": str(e), "sustained_buying": [], "live_spikes": [], "spike_reversals": [], "buy_the_dip": []})

    symbols = get_pinned_symbols()
    prev_day_means, prev_day_stds = _prev_day_avg_rate_lookup()
    sustained, spikes, reversals, dips = [], [], [], []
    for symbol in symbols:
        acc = get_accumulation_signal(symbol)
        if acc and acc["is_sustained_buying"]:
            sustained.append({"symbol": symbol, **acc})
        spike = get_spike_signal(symbol, prev_day_avg_rate=prev_day_means.get(symbol), prev_day_std_rate=prev_day_stds.get(symbol))
        if spike and spike["is_spike"]:
            spikes.append({"symbol": symbol, **spike})
        reversal = get_spike_reversal_signal(symbol)
        if reversal and reversal["is_reversing"]:
            reversals.append({"symbol": symbol, **reversal})
        dip = get_dip_reversal_signal(symbol)
        if dip and dip["is_buy_the_dip"]:
            dips.append({"symbol": symbol, **dip})
    sustained.sort(key=lambda r: (r["buy_bucket_ratio"], r["price_change_pct"]), reverse=True)
    spikes.sort(key=lambda r: r["volume_rate_ratio"], reverse=True)
    reversals.sort(key=lambda r: r["pullback_pct"], reverse=True)
    dips.sort(key=lambda r: r["bounce_pct"], reverse=True)
    return jsonify({"sustained_buying": sustained, "live_spikes": spikes, "spike_reversals": reversals, "buy_the_dip": dips, "symbols_watched": len(symbols)})


@app.route("/live-spikes")
def live_spikes_page():
    """Dedicated page for the live mid-spike detector (see
    /api/live-triggers) -- split out from /herd so it can be watched on its
    own without the rest of the Herd page's polled-cadence content."""
    return render_template("live_spikes.html")


def _groww_intraday_cost(buy_value: float, sell_value: float) -> float:
    """Itemized INTRADAY equity round-trip cost on Groww, in rupees, as an
    honest replacement for a flat cost-% estimate -- these charges don't
    scale as a single flat percentage (brokerage is capped, several are
    one-sided), so a genuine per-trade calculation is more accurate than
    ROUND_TRIP_COST_PCT (which stays as-is for backtest/intraday_backtest.py's
    own already-published historical report, unrelated to this).

    Rates as of this app's most recent knowledge -- Groww (and every
    discount broker) revises these periodically, so treat this as a close
    estimate, not a live fee-schedule fetch:
      - Brokerage: min(Rs 20, 0.1% of trade value), charged per executed
        order (so once on the buy leg, once on the sell leg).
      - STT (Securities Transaction Tax): 0.025% of the SELL value only
        (intraday equity).
      - Exchange transaction charges (NSE): ~0.00297% of trade value, both
        legs.
      - SEBI charges: Rs 10 per crore (0.0001%), both legs.
      - Stamp duty: 0.003% of the BUY value only.
      - GST: 18% on (brokerage + exchange transaction charges + SEBI
        charges) -- NOT on STT or stamp duty, which are taxes themselves.
    Returns the total in rupees across both legs of the round trip."""
    brokerage_buy = min(20.0, 0.001 * buy_value)
    brokerage_sell = min(20.0, 0.001 * sell_value)
    stt = 0.00025 * sell_value
    exchange_charges = 0.0000297 * (buy_value + sell_value)
    sebi_charges = 0.000001 * (buy_value + sell_value)
    stamp_duty = 0.00003 * buy_value
    gst = 0.18 * (brokerage_buy + brokerage_sell + exchange_charges + sebi_charges)
    return brokerage_buy + brokerage_sell + stt + exchange_charges + sebi_charges + stamp_duty + gst


@app.route("/range-trading")
def range_trading_page():
    """A single statistical prediction: for every stock whose own 5-year
    daily history clears feasibility (>=75% genuine range days), trend
    (rising on the whole), and a PROVEN >=70% out-of-sample accuracy (see
    run_range_feasibility.py / swing_day_assessment /
    backtest/swing_day_backtest.py -- how often this stock's own
    backtested typical-swing estimate has landed within a reasonable
    tolerance of what actually happened), where is price likely to trade
    today. Precomputed by run_range_feasibility.py on a ~15-min cadence,
    all day.

    Deliberately does NOT show range_trading_signal's separate live
    intraday ADX "buy near support" trigger -- that's a different, distinct
    concept (today's own 5-min bars, no backtest) computed from a
    different anchor price, and showing both on one page produced THREE
    different "expected low/high" numbers for the same stock, which is
    confusing, not useful. This page is the backtested prediction, only.

    If ?amount= is given, shows what happens if that WHOLE amount goes into
    EACH stock independently -- NOT split across the 10 (that's a different
    question; this answers "if I go all-in on just this one, what do I
    make"), and NOT risk-based position sizing either (a fixed risk budget
    kept shrinking positions to 1-2 shares on anything but a cheap stock).
    The prediction band IS the trade plan: buy at expected_low (this
    stock's own backtested, proven >=70%-accurate predicted support for
    today), target
    expected_high (the same band's predicted resistance), stop a small
    buffer below expected_low (see run_range_feasibility.py's
    STOP_BUFFER_PCT) -- NOT the current/live price, which is a target to
    react to, not a price to plan an order around. Shows GROSS profit/loss,
    itemized Groww intraday charges, and NET profit/loss (gross minus
    charges) per stock. No portfolio-level total -- since every row assumes
    the SAME whole amount independently, summing them would imply investing
    the amount 10 times over, which isn't real."""
    amount = request.args.get("amount", type=float)

    def _size_each_stock(candidates: list, entry_key: str, target_key: str, stop_key: str) -> None:
        """Full `amount` into EACH candidate independently (already capped
        to <=10 by the caller) -- adds shares/gross/net/charges fields in
        place. Marks sizing_skipped_reason on any candidate with no valid
        entry/target/stop or that doesn't fit even 1 share."""
        for c in candidates:
            entry, target, stop = c.get(entry_key), c.get(target_key), c.get(stop_key)
            if not entry or entry <= 0:
                c["sizing_skipped_reason"] = "No valid entry price"
                continue
            shares = math.floor(amount / entry)
            if shares < 1:
                c["sizing_skipped_reason"] = f"Even 1 share (₹{entry:.2f}) doesn't fit this amount"
                continue
            buy_value = shares * entry
            c["shares"] = shares
            c["allocated"] = round(buy_value, 2)
            if target:
                sell_value_target = shares * target
                cost_target = _groww_intraday_cost(buy_value, sell_value_target)
                c["gross_profit_if_target"] = round(sell_value_target - buy_value, 2)
                c["net_profit_if_target"] = round((sell_value_target - buy_value) - cost_target, 2)
                c["charges_if_target"] = round(cost_target, 2)
            if stop:
                sell_value_stop = shares * stop
                cost_stop = _groww_intraday_cost(buy_value, sell_value_stop)
                c["gross_loss_if_stop"] = round(sell_value_stop - buy_value, 2)
                c["net_loss_if_stop"] = round((sell_value_stop - buy_value) - cost_stop, 2)
                c["charges_if_stop"] = round(cost_stop, 2)

    feasible_rows = []
    feasibility_file = latest_file("*_range_feasibility.csv")
    if feasibility_file:
        fdf = pd.read_csv(feasibility_file)
        if not fdf.empty:
            feasible_rows = _records(fdf)
    # Top 10 by today's confidence (the CSV already comes sorted confidence
    # -> feasibility -> price, see run_range_feasibility.py) -- the
    # calculator only runs against the strongest reads for the day, not
    # the full tail of the list.
    feasible_rows = feasible_rows[:10]

    if amount and amount > 0:
        _size_each_stock(feasible_rows, "buy_price", "target", "stop")

    return render_template("range_trading.html", feasible_rows=feasible_rows, amount=amount)


@app.route("/herd")
def herd():
    """Market-wide 'herd mentality' view: aggregates the full scored
    universe (not just the top picks) to show where the crowd/institutions
    are actually piling in or out today -- breadth, order-book buy/sell
    pressure, bulk/block deal flow, movers, and news attention."""
    swing_file = latest_file("*_all_scored.csv")
    intraday_file = latest_file("*_all_scored_intraday.csv")
    if not swing_file and not intraday_file:
        return render_template("herd.html", has_data=False)

    n = request.args.get("n", default=15, type=int)
    n = max(5, min(n, 30))

    breadth = {}
    fii_dii = None
    intensity = {}
    top_buy_pressure = top_sell_pressure = []
    top_bulk_buying = top_bulk_selling = []
    top_gainers = top_losers = []
    most_talked = []

    if swing_file:
        df = pd.read_csv(swing_file)
        breadth["swing"] = {
            "buy": int((df["signal"] == "BUY").sum()),
            "sell": int((df["signal"] == "SELL").sum()),
            "hold": int((df["signal"] == "HOLD").sum()),
            "total": len(df),
        }
        if "fii_dii_tilt" in df and not df.empty:
            fii_dii = float(df["fii_dii_tilt"].iloc[0])

        # "Intensity" = how hard the market is moving right now, not which way --
        # average magnitude (not signed average, which would net winners against
        # losers and hide a genuinely volatile/choppy session) of each stock's move.
        mom5 = df["mom_5d"].dropna()
        if not mom5.empty:
            avg_abs_5d = float(mom5.abs().mean()) * 100
            big_movers_5d = int((mom5.abs() >= 0.05).sum())  # |move| >= 5% over 5 sessions
            intensity["swing"] = {
                "avg_abs_move_pct": round(avg_abs_5d, 2),
                "big_movers": big_movers_5d,
                "total": len(mom5),
                "level": _intensity_level(avg_abs_5d, thresholds=(2.0, 4.0, 7.0)),
            }

        flow = df.dropna(subset=["buy_pct", "sell_pct"]).copy()
        if not flow.empty:
            flow["imbalance"] = flow["buy_pct"] - flow["sell_pct"]
            top_buy_pressure = _records(flow.sort_values("imbalance", ascending=False).head(n))
            top_sell_pressure = _records(flow.sort_values("imbalance", ascending=True).head(n))

        bulk = df[df["bulk_block_score"] != 0].copy()
        if not bulk.empty:
            top_bulk_buying = _records(bulk.sort_values("bulk_block_score", ascending=False).head(n).query("bulk_block_score > 0"))
            top_bulk_selling = _records(bulk.sort_values("bulk_block_score", ascending=True).head(n).query("bulk_block_score < 0"))

        movers = df.dropna(subset=["mom_5d"])
        top_gainers = _records(movers.sort_values("mom_5d", ascending=False).head(n))
        top_losers = _records(movers.sort_values("mom_5d", ascending=True).head(n))

        talked = df[df["article_count"] > 0]
        most_talked = _records(talked.sort_values("article_count", ascending=False).head(n))

    if intraday_file:
        idf = pd.read_csv(intraday_file)
        breadth["intraday"] = {
            "buy": int((idf["signal"] == "BUY").sum()),
            "sell": int((idf["signal"] == "SELL").sum()),
            "hold": int((idf["signal"] == "HOLD").sum()),
            "total": len(idf),
        }
        move = idf["intrahour_return_pct"].dropna()
        if not move.empty:
            avg_abs_today = float(move.abs().mean())
            intensity["intraday"] = {
                "avg_abs_move_pct": round(avg_abs_today, 2),
                "big_movers": int((move.abs() >= 2.0).sum()),  # |move| >= 2% in the first hour alone
                "total": len(move),
                "level": _intensity_level(avg_abs_today, thresholds=(0.5, 1.5, 3.0)),
            }

    # Live market pulse -- actual traded buy-side vs sell-side volume on the
    # most recent 5-min bar, refreshed by run_momentum_shift.py every 5 min
    # throughout the session. Distinct from buy_pct/sell_pct above (which is
    # a live order-book quote, not traded volume) and from mom_5d (a 5-day
    # price move, not a volume split) -- this is "who's actually trading
    # right now, and which way."
    pulse = None
    top_buy_volume = top_sell_volume = []
    max_bought = max_sold = None
    volume_chart_json = None
    pulse_file = latest_file("*_market_pulse.csv")
    if pulse_file:
        pdf = pd.read_csv(pulse_file)
        if not pdf.empty:
            pulse = _records(pdf)[0]

    pulse_history_json = None
    pulse_history_count = 0
    pulse_history_file = latest_file("*_market_pulse_history.csv")
    if pulse_history_file:
        hdf = pd.read_csv(pulse_history_file)
        pulse_history_count = len(hdf)
        if not hdf.empty:
            pulse_history_json = json.dumps({
                "as_of": hdf["as_of"].str.slice(11, 16).tolist(),  # "YYYY-MM-DD HH:MM:SS" -> "HH:MM"
                "buy_volume_pct": hdf["buy_volume_pct"].tolist(),
                "sell_volume_pct": hdf["sell_volume_pct"].tolist(),
                "buy_volume": hdf["buy_volume"].tolist(),
                "sell_volume": hdf["sell_volume"].tolist(),
                "total_volume": (hdf["buy_volume"] + hdf["sell_volume"]).tolist(),
            })

    pulse_live = False
    sustained_buying = []
    buy_the_dip = []
    pulse_detail_file = latest_file("*_market_pulse_detail.csv")
    if pulse_detail_file:
        ddf = pd.read_csv(pulse_detail_file)
        if not ddf.empty:
            buy_side = ddf[ddf["side"] == "buy"].sort_values("volume", ascending=False)
            sell_side = ddf[ddf["side"] == "sell"].sort_values("volume", ascending=False)
            top_buy_volume = _records(buy_side.head(n))
            top_sell_volume = _records(sell_side.head(n))
            max_bought = top_buy_volume[0] if top_buy_volume else None
            max_sold = top_sell_volume[0] if top_sell_volume else None

            # Combined buy+sell leaderboard by raw traded volume, for the
            # chart -- sorted ascending so Plotly's horizontal bars read
            # highest-volume-at-top (Plotly draws category axes bottom-up).
            top_movers = ddf.sort_values("volume", ascending=False).head(25).sort_values("volume", ascending=True)
            volume_chart_json = json.dumps({
                "symbols": top_movers["symbol"].tolist(),
                "volume": top_movers["volume"].round(0).tolist(),
                "side": top_movers["side"].tolist(),
                "bar_return_pct": top_movers["bar_return_pct"].round(2).tolist(),
                "signal": top_movers["signal"].tolist() if "signal" in top_movers else [""] * len(top_movers),
            })

            # Live overlay: the polled buy/sell leaderboard only refreshes
            # once every ~5 min (each run_momentum_shift.py cycle takes
            # ~4 min to complete), so the page's own 30s auto-refresh often
            # just re-shows the same stale numbers. Rather than stream the
            # whole market (hundreds of symbols, real memory cost on this
            # box), subscribe ONLY today's top-10-by-volume names -- the
            # polled data itself picks the watchlist -- to Kite's live tick
            # feed, and recompute just the top-10 leaderboard from that in
            # real time. The broader market-wide `pulse` summary above
            # stays on the polled cadence.
            try:
                from data.kite_stream import get_accumulation_signal, get_dip_reversal_signal, get_live_pulse_rows, unsubscribe_idle, watch_pulse_leaders
                from signals.momentum_shift import aggregate_pulse_rows

                leader_symbols = list(dict.fromkeys(
                    buy_side.head(10)["symbol"].tolist() + sell_side.head(10)["symbol"].tolist()
                ))
                unsubscribe_idle()
                watching = watch_pulse_leaders(leader_symbols)
                if watching:
                    live_rows = get_live_pulse_rows(watching)
                    if len(live_rows) >= 4:  # enough of the watchlist streaming to be worth trusting over the poll
                        live_agg = aggregate_pulse_rows(live_rows)
                        live_by_symbol = pd.DataFrame(live_agg["by_symbol"])
                        live_buy = live_by_symbol[live_by_symbol["side"] == "buy"].sort_values("volume", ascending=False)
                        live_sell = live_by_symbol[live_by_symbol["side"] == "sell"].sort_values("volume", ascending=False)
                        if not live_buy.empty:
                            top_buy_volume = _records(live_buy.head(10))
                            max_bought = top_buy_volume[0]
                        if not live_sell.empty:
                            top_sell_volume = _records(live_sell.head(10))
                            max_sold = top_sell_volume[0]
                        pulse_live = True

                    # Sustained buying: among today's top-traded names, which
                    # ones have been bought steadily over the last ~15 min
                    # (buying holding up across most of that window, price
                    # net higher over it too) rather than a single spike
                    # that's already faded -- see get_accumulation_signal's
                    # docstring for exactly what this checks and why a
                    # single "volume is high right now" reading isn't enough
                    # to tell the two apart.
                    for symbol in watching:
                        acc = get_accumulation_signal(symbol)
                        if acc and acc["is_sustained_buying"]:
                            sustained_buying.append({"symbol": symbol, **acc})
                    sustained_buying.sort(key=lambda r: (r["buy_bucket_ratio"], r["price_change_pct"]), reverse=True)

                    # Mid-spike now lives on its own page (/live-spikes,
                    # backed by /api/live-triggers) so it can update every
                    # 2s without a full page reload -- watch_pulse_leaders()
                    # above still pins this same watchlist for that endpoint
                    # to read.

                    # Buy the dip: price pulled back from a recent local
                    # high and is now confirmed bouncing off a local low.
                    for symbol in watching:
                        dip = get_dip_reversal_signal(symbol)
                        if dip and dip["is_buy_the_dip"]:
                            buy_the_dip.append({"symbol": symbol, **dip})
                    buy_the_dip.sort(key=lambda r: r["bounce_pct"], reverse=True)
            except Exception as e:
                log.warning("Live pulse overlay unavailable (non-fatal, using polled data): %s", e)

    return render_template(
        "herd.html",
        has_data=True,
        n=n,
        run_date=(swing_file or intraday_file).stem.split("_")[0],
        breadth=breadth,
        fii_dii=fii_dii,
        intensity=intensity,
        pulse=pulse,
        pulse_history_json=pulse_history_json,
        pulse_history_count=pulse_history_count,
        max_bought=max_bought,
        max_sold=max_sold,
        top_buy_volume=top_buy_volume,
        top_sell_volume=top_sell_volume,
        pulse_live=pulse_live,
        sustained_buying=sustained_buying,
        buy_the_dip=buy_the_dip,
        volume_chart_json=volume_chart_json,
        top_buy_pressure=top_buy_pressure,
        top_sell_pressure=top_sell_pressure,
        top_bulk_buying=top_bulk_buying,
        top_bulk_selling=top_bulk_selling,
        top_gainers=top_gainers,
        top_losers=top_losers,
        most_talked=most_talked,
    )


@app.route("/search")
def search():
    query = request.args.get("symbol", "").strip().upper()
    result, intraday_result, not_found = None, None, False

    if query:
        swing_file = latest_file("*_all_scored.csv")
        if swing_file:
            df = pd.read_csv(swing_file)
            match = df[df["symbol"] == query]
            if not match.empty:
                result = _records(match)[0]

        intraday_file = latest_file("*_all_scored_intraday.csv")
        if intraday_file:
            idf = pd.read_csv(intraday_file)
            imatch = idf[idf["symbol"] == query]
            if not imatch.empty:
                intraday_result = _records(imatch)[0]

        not_found = result is None and intraday_result is None

    return render_template("search.html", query=query, result=result, intraday_result=intraday_result, not_found=not_found)


@app.route("/portfolio-builder")
def portfolio_builder_page():
    """Turns today's confirmed BUY signals into a diversified, risk-sized
    allocation for a rupee amount entered at runtime (not a fixed config
    value) -- see signals/portfolio_builder.py for the allocation logic.

    Two modes, picked via ?mode=: "intraday" (default -- confirmed breakout
    -> market pressure -> composite BUY tiers, meant to be squared off
    same-day/short-swing) or "long_term" (stocks in a rising trend on BOTH
    the ~1-week AND ~1-month window, meant to be held up to about a week,
    with a trend-following sell trigger -- see below)."""
    from signals.portfolio_builder import build_diversified_portfolio

    amount = request.args.get("amount", type=float)
    risk_pct_input = request.args.get("risk_pct", default=1.0, type=float)
    risk_pct_input = max(0.1, min(risk_pct_input, 5.0))  # sane guardrail: 0.1%-5% risk per trade
    mode = request.args.get("mode", default="intraday")
    if mode not in ("intraday", "long_term"):
        mode = "intraday"

    result = None
    candidate_count = 0
    if amount and amount > 0:
        candidates = []
        seen = set()
        sma_5d_by_symbol = {}

        if mode == "intraday":
            # Strongest conviction first: confirmed breakouts already carry a
            # real entry/target/stop from the Pressure->Confirmation->Entry->SL
            # checklist, not a generic volatility-based estimate.
            breakouts_file = latest_file("*_breakouts.csv")
            if breakouts_file:
                bdf = pd.read_csv(breakouts_file)
                for _, row in bdf.iterrows():
                    candidates.append({"symbol": row["symbol"], "entry": row["entry"], "stop": row["stop"], "target": row["target"], "source": "Confirmed breakout"})
                    seen.add(row["symbol"])

            # Fallback tier when Confirmed Breakouts don't fill the portfolio:
            # stocks with a Bullish/Strong-bullish Market Pressure Score. Only
            # ever actually used for whatever slots breakouts didn't fill (this
            # list is capped at max_positions downstream), by explicit request
            # after the backtest showed this score has ~zero measured
            # correlation with 30/60-min forward returns (13,033 samples, see
            # /backtest/pressure) -- weaker conviction than a confirmed
            # breakout, used here as a real-time momentum/volume proxy, not a
            # validated entry signal.
            pressure_file = latest_file("*_market_pressure.csv")
            if pressure_file:
                mpdf = pd.read_csv(pressure_file)
                if "entry" in mpdf.columns and "stop" in mpdf.columns:  # older files predate these columns
                    mpdf = mpdf.dropna(subset=["entry", "stop"])
                    mpdf = mpdf[~mpdf["symbol"].isin(seen)].sort_values("total", ascending=False)
                    for _, row in mpdf.iterrows():
                        candidates.append({"symbol": row["symbol"], "entry": row["entry"], "stop": row["stop"], "target": row["target"], "source": "Market Pressure"})
                        seen.add(row["symbol"])

            # Fill out diversification with today's broader composite BUY picks
            # (target/stop already computed off the stock's own realized
            # volatility -- see signals/scoring.py) for names not already covered.
            picks_file = latest_picks_file()
            if picks_file:
                pdf = pd.read_csv(picks_file)
                pdf = pdf[(pdf["signal"] == "BUY") & (~pdf["symbol"].isin(seen))].sort_values("composite_score", ascending=False)
                for _, row in pdf.iterrows():
                    candidates.append({"symbol": row["symbol"], "entry": row["last_price"], "stop": row.get("stop_loss_price"), "target": row.get("target_price"), "source": "Composite BUY"})
        else:
            # Long-term (up to ~1 week hold): stocks rising on BOTH the
            # ~1-week (mom_5d) AND ~1-month (mom_20d) window -- a single
            # positive window alone is too easily just noise; requiring
            # both is a cheap, unbacktested-but-reasoned filter for an
            # actual sustained trend, not a one-day pop. Reads the FULL
            # scored universe (not just the top-N picks) so a real trend
            # isn't missed just because the stock's overall composite score
            # didn't crack today's top N on other factors. Illustrative
            # thresholds (1%+ over the week, 3%+ over the month), not
            # backtested for this specific filter.
            all_scored_file = latest_file("*_all_scored.csv")
            if all_scored_file:
                adf = pd.read_csv(all_scored_file)
                needed = {"mom_5d", "mom_20d", "signal", "last_price", "stop_loss_price", "target_price"}
                if needed.issubset(adf.columns):
                    adf = adf[
                        (adf["signal"] == "BUY")
                        & (adf["mom_5d"] >= 0.01)
                        & (adf["mom_20d"] >= 0.03)
                    ].sort_values("composite_score", ascending=False)
                    for _, row in adf.iterrows():
                        candidates.append({"symbol": row["symbol"], "entry": row["last_price"], "stop": row.get("stop_loss_price"), "target": row.get("target_price"), "source": "Rising trend (1w+1m)"})
                        seen.add(row["symbol"])
                        if "sma_5d" in adf.columns and pd.notna(row.get("sma_5d")):
                            sma_5d_by_symbol[row["symbol"]] = float(row["sma_5d"])

        candidate_count = len(candidates)
        result = build_diversified_portfolio(candidates, amount=amount, risk_pct_per_trade=risk_pct_input / 100)
        if mode == "long_term" and result:
            # Trend-following sell trigger, separate from (usually wider
            # than) the volatility-based stop-loss: if price closes below
            # its own weekly (5-day) average, the trend this position was
            # bought for is arguably already broken -- sell rather than
            # wait for the stop.
            for p in result["positions"]:
                p["sma_5d"] = round(sma_5d_by_symbol[p["symbol"]], 2) if p["symbol"] in sma_5d_by_symbol else None

    return render_template(
        "portfolio_builder.html",
        amount=amount,
        risk_pct=risk_pct_input,
        mode=mode,
        result=result,
        candidate_count=candidate_count,
    )


# yfinance's "Nd" daily period counts trading days, not calendar days
# (empirically confirmed: period="1825d" returns ~7.3 calendar years, not 5)
# -- so the "days" values below are trading-day counts (~252/calendar year).
CHART_RANGES = {
    "1d": {"label": "1D", "kind": "intraday", "period": "1d", "interval": "5m"},
    "1w": {"label": "1W", "kind": "intraday", "period": "5d", "interval": "5m"},
    "3mo": {"label": "3M", "kind": "daily", "days": 63},
    "6mo": {"label": "6M", "kind": "daily", "days": 126},
    "1y": {"label": "1Y", "kind": "daily", "days": 252},
    "2y": {"label": "2Y", "kind": "daily", "days": 504},
    "5y": {"label": "5Y", "kind": "daily", "days": 1260},
}


@app.route("/chart/<symbol>")
def chart(symbol):
    from data.price_fetch import get_price_source
    from signals.chart_indicators import breakout_confirmation_signal, breakout_retest_signal, compute_chart_payload, compute_time_of_day_rvol, _daily_trend_bullish, intraday_trade_verdict, market_pressure_score, swing_trade_verdict

    symbol = symbol.strip().upper()
    range_key = request.args.get("range", default="1y")
    if range_key not in CHART_RANGES:
        range_key = "1y"
    preset = CHART_RANGES[range_key]

    # Live tick-level volume (Kite WebSocket) -- genuinely real-time, not a
    # polled approximation. Subscribing is cheap/idempotent (no-op if
    # already watching this symbol); returns None gracefully if Kite isn't
    # configured or the live connection isn't up, in which case the
    # template falls back to the 5-min-bar Volume Intensity card below.
    from data.kite_stream import get_live_volume, unsubscribe_idle, watch
    live_volume = None
    try:
        unsubscribe_idle()
        if watch(symbol):
            live_volume = get_live_volume(symbol, window_seconds=30)
    except Exception as e:
        log.warning("Live volume stream unavailable for %s (non-fatal): %s", symbol, e)

    scored = {}
    for pattern in ("*_all_scored.csv", "*_all_scored_intraday.csv"):
        f = latest_file(pattern)
        if f:
            df = pd.read_csv(f)
            match = df[df["symbol"] == symbol]
            if not match.empty:
                scored.update(_records(match)[0])

    # Volume intensity vs today's busiest stock -- precomputed by
    # run_daily.py (every ~15 min during market hours) across the same
    # intraday-liquid universe used everywhere else, so this is a cheap
    # CSV lookup, not a live fetch.
    volume_intensity = None
    vi_file = latest_file("*_volume_intensity.csv")
    if vi_file:
        vidf = pd.read_csv(vi_file)
        if not vidf.empty:
            leader = vidf.iloc[0]
            match = vidf[vidf["symbol"] == symbol]
            if not match.empty:
                row = match.iloc[0]
                rank = int(match.index[0]) + 1
                volume_intensity = {
                    "symbol": symbol,
                    "last_5m_turnover": float(row["last_5m_turnover"]),
                    "today_total_turnover": float(row["today_total_turnover"]),
                    "last_5m_volume": float(row["last_5m_volume"]),
                    "today_total_volume": float(row["today_total_volume"]),
                    "rank": rank,
                    "universe_size": len(vidf),
                    "leader_symbol": str(leader["symbol"]),
                    "leader_total_turnover": float(leader["today_total_turnover"]),
                    "pct_of_leader": round(float(row["today_total_turnover"]) / float(leader["today_total_turnover"]) * 100, 1) if leader["today_total_turnover"] else 0.0,
                }

    try:
        price_source = get_price_source()
        if preset["kind"] == "intraday":
            ohlc = price_source.get_intraday_ohlc([symbol], period=preset["period"], interval=preset["interval"])
        else:
            ohlc = price_source.get_ohlc([symbol], days=preset["days"])
    except Exception as e:
        return render_template("chart.html", has_data=False, symbol=symbol, error=str(e), range_key=range_key, ranges=CHART_RANGES)

    df = ohlc.get(symbol)
    if df is None or df.empty or len(df) < 20:
        return render_template("chart.html", has_data=False, symbol=symbol, error=None, range_key=range_key, ranges=CHART_RANGES)

    payload = compute_chart_payload(df)
    # SMA50/SMA200 need far more history than a 1D/1W intraday window has --
    # swing_trade_verdict degrades gracefully (those checklist items just
    # read False) rather than being hidden, so it's still shown, just
    # correctly unable to confirm the longer-term factors on short ranges.
    swing = swing_trade_verdict(payload, target_price=scored.get("target_price"), stop_loss_price=scored.get("stop_loss_price"))

    # Intraday report always uses FRESH same-day 5-min bars, regardless of
    # which range is selected for the chart above -- VWAP/RSI/EMA computed
    # from daily bars describe the whole fetched window, not "right now",
    # and produced real false-bullish reads on names that were actually
    # rolling over in the current session. If the chart itself is already
    # showing 1D, reuse that fetch instead of hitting the API twice.
    intraday_report = None
    pressure = None
    breakout = None
    retest = None
    try:
        # Always a "1mo" fetch here (never reuse the 1D chart's own `df`,
        # even though the underlying bars overlap) -- time-of-day RVOL needs
        # the prior sessions' bars at each clock-time slot, not just today's.
        multi_day_df = price_source.get_intraday_ohlc([symbol], period="1mo", interval="5m").get(symbol)
        if multi_day_df is not None and not multi_day_df.empty:
            today = multi_day_df.index.normalize().max()
            intraday_df = multi_day_df[multi_day_df.index.normalize() == today]
        else:
            intraday_df = None
        if intraday_df is not None and len(intraday_df) >= 15:
            rvol_tod = compute_time_of_day_rvol(multi_day_df)
            intraday_payload = compute_chart_payload(intraday_df)
            intraday_report = intraday_trade_verdict(intraday_payload, rvol_tod=rvol_tod)
            pressure = market_pressure_score(intraday_payload, buy_pct=scored.get("buy_pct"), sell_pct=scored.get("sell_pct"), sentiment_score=scored.get("sentiment_score"), rvol_tod=rvol_tod)

            # Daily-trend context so a breakout confirmation can't fire as
            # STRONG BUY off nothing but a bounce inside a real downtrend --
            # reuse the already-fetched daily `df` if this view is already
            # showing daily bars, otherwise a small separate fetch. Also
            # feeds check #8 (min reward:risk to the next daily resistance).
            if preset["kind"] == "daily":
                daily_df_for_breakout = df
            else:
                try:
                    daily_df_for_breakout = price_source.get_ohlc([symbol], days=252).get(symbol)
                except Exception:
                    daily_df_for_breakout = None
            daily_trend = _daily_trend_bullish(daily_df_for_breakout)
            daily_highs = daily_df_for_breakout["high"].tolist() if daily_df_for_breakout is not None and not daily_df_for_breakout.empty else None
            breakout = breakout_confirmation_signal(intraday_payload, daily_trend_bullish=daily_trend, rvol_tod=rvol_tod, daily_highs=daily_highs)
            retest = breakout_retest_signal(intraday_payload, daily_trend_bullish=daily_trend, rvol_tod=rvol_tod)
    except Exception as e:
        log.warning("Intraday report fetch failed for %s (non-fatal): %s", symbol, e)

    return render_template(
        "chart.html",
        has_data=True,
        symbol=symbol,
        scored=scored or None,
        swing=swing,
        intraday_report=intraday_report,
        pressure=pressure,
        breakout=breakout,
        retest=retest,
        volume_intensity=volume_intensity,
        live_volume=live_volume,
        range_key=range_key,
        ranges=CHART_RANGES,
        is_intraday_range=preset["kind"] == "intraday",
        chart_json=json.dumps(payload),
    )


@app.route("/scalp")
def scalp():
    f = latest_file("*_scalp.csv")
    if not f:
        return render_template("scalp.html", has_data=False)
    df = pd.read_csv(f)
    return render_template("scalp.html", has_data=not df.empty, run_date=f.stem.replace("_scalp", ""), rows=_records(df))


@app.route("/premarket")
def premarket():
    f = latest_file("*_premarket.csv")
    if not f:
        return render_template("premarket.html", has_data=False)
    df = pd.read_csv(f)
    n = request.args.get("n", default=20, type=int)
    n = max(5, min(n, len(df)))
    return render_template("premarket.html", has_data=not df.empty, run_date=f.stem.replace("_premarket", ""), n=n, rows=_records(df.head(n)))


@app.route("/momentum-shift")
def momentum_shift():
    f = latest_file("*_momentum_shift.csv")
    if not f:
        return render_template("momentum_shift.html", has_data=False)
    df = pd.read_csv(f)
    return render_template("momentum_shift.html", has_data=not df.empty, run_date=f.stem.replace("_momentum_shift", ""), rows=_records(df))


@app.route("/futures")
def futures():
    f = latest_file("*_futures.csv")
    if not f:
        return render_template("futures.html", has_data=False, title="Futures", nav_label="futures")
    df = pd.read_csv(f)
    return render_template("futures.html", has_data=not df.empty, run_date=f.stem.replace("_futures", ""), rows=_records(df), title="Futures", nav_label="futures")


@app.route("/commodities")
def commodities():
    f = latest_file("*_commodities.csv")
    if not f:
        return render_template("futures.html", has_data=False, title="Commodities (MCX)", nav_label="commodities")
    df = pd.read_csv(f)
    return render_template("futures.html", has_data=not df.empty, run_date=f.stem.replace("_commodities", ""), rows=_records(df), title="Commodities (MCX)", nav_label="commodities")


@app.route("/options")
def options():
    f = latest_file("*_options.csv")
    if not f:
        return render_template("options.html", has_data=False)
    df = pd.read_csv(f)
    return render_template("options.html", has_data=not df.empty, run_date=f.stem.replace("_options", ""), rows=_records(df))


def _current_prices() -> dict:
    """Best-effort current price lookup from whatever's been scored today."""
    prices = {}
    for pattern in ("*_all_scored.csv", "*_all_scored_intraday.csv"):
        f = latest_file(pattern)
        if f:
            df = pd.read_csv(f)
            prices.update(dict(zip(df["symbol"], df["last_price"])))
    return prices


@app.route("/portfolio", methods=["GET"])
@require_auth
def portfolio():
    from signals.portfolio import compute_pnl, get_user_email, load_portfolio

    username = request.authorization.username
    df = load_portfolio(username)
    df = compute_pnl(df, _current_prices())
    email = get_user_email(username)

    return render_template(
        "portfolio.html",
        username=username,
        email=email,
        holdings=_records(df) if not df.empty else [],
    )


@app.route("/portfolio/add", methods=["POST"])
@require_auth
def portfolio_add():
    from signals.portfolio import add_holding

    username = request.authorization.username
    symbol = request.form.get("symbol", "").strip()
    quantity = request.form.get("quantity", "").strip()
    buy_price = request.form.get("buy_price", "").strip()
    if symbol and quantity and buy_price:
        try:
            add_holding(username, symbol, float(quantity), float(buy_price))
        except ValueError:
            pass
    return _redirect_portfolio()


@app.route("/portfolio/remove", methods=["POST"])
@require_auth
def portfolio_remove():
    from signals.portfolio import remove_holding

    username = request.authorization.username
    symbol = request.form.get("symbol", "").strip()
    if symbol:
        remove_holding(username, symbol)
    return _redirect_portfolio()


@app.route("/portfolio/email", methods=["POST"])
@require_auth
def portfolio_email():
    from signals.portfolio import set_user_email

    username = request.authorization.username
    email = request.form.get("email", "").strip()
    set_user_email(username, email)
    return _redirect_portfolio()


def _redirect_portfolio():
    from flask import redirect

    return redirect("/portfolio")


if __name__ == "__main__":
    if not DASHBOARD_USERS:
        raise SystemExit("Set DASHBOARD_USERS (or DASHBOARD_USER/DASHBOARD_PASSWORD) before running -- refusing to serve without auth on a public bind.")
    app.run(host="0.0.0.0", port=5000, debug=False)
