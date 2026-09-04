"""Full technical-indicator set for the per-stock chart page (dashboard
/chart/<symbol>). Separate from signals/technical.py, which only needs the
latest value of a handful of indicators to feed the composite score -- this
module computes whole series (Wilder-smoothed where that's the standard
convention) for plotting.
"""
import numpy as np
import pandas as pd

from common.utils import ROOT, get_logger

log = get_logger(__name__)


def _wilder_smooth(series: pd.Series, period: int) -> pd.Series:
    """Wilder's smoothing (used by RSI/ATR/ADX) -- an EMA with alpha=1/period,
    seeded by a simple mean of the first `period` values."""
    return series.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def sma(close: pd.Series, period: int) -> pd.Series:
    return close.rolling(period, min_periods=period).mean()


def ema(close: pd.Series, period: int) -> pd.Series:
    return close.ewm(span=period, adjust=False, min_periods=period).mean()


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> dict:
    macd_line = ema(close, fast) - ema(close, slow)
    signal_line = macd_line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return {"macd": macd_line, "signal": signal_line, "hist": macd_line - signal_line}


def rsi_series(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = _wilder_smooth(delta.clip(lower=0), period)
    loss = _wilder_smooth(-delta.clip(upper=0), period)
    rs = gain / loss.replace(0, np.nan)
    r = 100 - (100 / (1 + rs))
    return r.where(loss != 0, 100.0).fillna(50.0)


def bollinger_bands(close: pd.Series, period: int = 20, n_std: float = 2.0) -> dict:
    mid = sma(close, period)
    std = close.rolling(period, min_periods=period).std()
    return {"upper": mid + n_std * std, "mid": mid, "lower": mid - n_std * std}


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift(1)
    return pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    return _wilder_smooth(true_range(high, low, close), period)


def stochastic(high: pd.Series, low: pd.Series, close: pd.Series, k_period: int = 14, d_period: int = 3) -> dict:
    lowest_low = low.rolling(k_period, min_periods=k_period).min()
    highest_high = high.rolling(k_period, min_periods=k_period).max()
    k = 100 * (close - lowest_low) / (highest_high - lowest_low).replace(0, np.nan)
    d = k.rolling(d_period, min_periods=d_period).mean()
    return {"k": k, "d": d}


def adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> dict:
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=high.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=high.index)

    tr_smooth = _wilder_smooth(true_range(high, low, close), period)
    plus_di = 100 * _wilder_smooth(plus_dm, period) / tr_smooth.replace(0, np.nan)
    minus_di = 100 * _wilder_smooth(minus_dm, period) / tr_smooth.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx_line = _wilder_smooth(dx.fillna(0), period)
    return {"adx": adx_line, "plus_di": plus_di, "minus_di": minus_di}


def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    direction = np.sign(close.diff().fillna(0))
    return (direction * volume).fillna(0).cumsum()


def vwap(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series) -> pd.Series:
    """Cumulative (session-to-date-of-window) VWAP -- an approximation on
    daily bars since true intraday VWAP needs tick/minute data; still useful
    as a volume-weighted fair-value reference line over the chart's window."""
    typical = (high + low + close) / 3
    cum_vol = volume.cumsum().replace(0, np.nan)
    return (typical * volume).cumsum() / cum_vol


def _series_to_list(s: pd.Series) -> list:
    return [None if pd.isna(v) else round(float(v), 4) for v in s]


def compute_chart_payload(df: pd.DataFrame) -> dict:
    """Takes an OHLCV DataFrame (columns: open/high/low/close/volume, indexed
    by date) and returns a JSON-serializable dict with the raw candles plus
    every indicator series, all aligned to the same date axis so the
    dashboard can plot them directly without recomputing anything client-side."""
    df = df.dropna(subset=["close"]).copy()
    o, h, l, c, v = df["open"], df["high"], df["low"], df["close"], df.get("volume", pd.Series(0, index=df.index))

    macd_vals = macd(c)
    bb = bollinger_bands(c)
    stoch = stochastic(h, l, c)
    adx_vals = adx(h, l, c)

    # Intraday bars (1D/1W chart views) have multiple rows per calendar date --
    # date-only labels would collide and make every bar of the day look
    # identical on the x-axis, so switch to a timestamp label whenever that's
    # the case. Daily-bar views (3M-5Y) keep the plain date.
    intraday = len(df.index) > 1 and df.index.normalize().nunique() < len(df.index)
    date_fmt = "%Y-%m-%d %H:%M" if intraday else "%Y-%m-%d"
    dates = [d.strftime(date_fmt) for d in df.index]

    return {
        "dates": dates,
        "open": _series_to_list(o),
        "high": _series_to_list(h),
        "low": _series_to_list(l),
        "close": _series_to_list(c),
        "volume": _series_to_list(v),
        "sma20": _series_to_list(sma(c, 20)),
        "sma50": _series_to_list(sma(c, 50)),
        "sma200": _series_to_list(sma(c, 200)),
        "ema12": _series_to_list(ema(c, 12)),
        "ema26": _series_to_list(ema(c, 26)),
        "bb_upper": _series_to_list(bb["upper"]),
        "bb_mid": _series_to_list(bb["mid"]),
        "bb_lower": _series_to_list(bb["lower"]),
        "volume_sma20": _series_to_list(sma(v, 20)),
        "rsi14": _series_to_list(rsi_series(c)),
        "macd": _series_to_list(macd_vals["macd"]),
        "macd_signal": _series_to_list(macd_vals["signal"]),
        "macd_hist": _series_to_list(macd_vals["hist"]),
        "stoch_k": _series_to_list(stoch["k"]),
        "stoch_d": _series_to_list(stoch["d"]),
        "atr14": _series_to_list(atr(h, l, c)),
        "adx14": _series_to_list(adx_vals["adx"]),
        "plus_di": _series_to_list(adx_vals["plus_di"]),
        "minus_di": _series_to_list(adx_vals["minus_di"]),
        "obv": _series_to_list(obv(c, v)),
        "vwap": _series_to_list(vwap(h, l, c, v)),
    }


def _last_valid(values: list):
    for v in reversed(values):
        if v is not None:
            return v
    return None


def intraday_verdict(payload: dict, buy_pct: float = None, sell_pct: float = None) -> dict:
    """Heuristic same-day-round-trip suitability report built from the series
    already in `payload` (compute_chart_payload's output) plus, if available,
    real order-book buy/sell pressure. This is a rule-based read of the
    indicators already on the chart -- not a forecast, and not investment
    advice; it scores *tradeability* (movement, liquidity, directional
    clarity) rather than predicting which way price goes."""
    close = _last_valid(payload["close"])
    atr = _last_valid(payload["atr14"])
    adx = _last_valid(payload["adx14"])
    plus_di = _last_valid(payload["plus_di"])
    minus_di = _last_valid(payload["minus_di"])
    rsi = _last_valid(payload["rsi14"])
    macd_hist = _last_valid(payload["macd_hist"])
    stoch_k = _last_valid(payload["stoch_k"])
    bb_upper = _last_valid(payload["bb_upper"])
    bb_lower = _last_valid(payload["bb_lower"])
    bb_mid = _last_valid(payload["bb_mid"])
    volume = _last_valid(payload["volume"])
    volume_sma20 = _last_valid(payload["volume_sma20"])
    vwap_last = _last_valid(payload["vwap"])

    factors = []
    score = 50.0  # start neutral; each factor nudges it up/down

    # 1. Range/volatility -- ATR as % of price. Too little movement and
    # there's nothing to capture net of costs; too much and stops get blown
    # through. Sweet spot is a moderate-to-wide daily range.
    if close and atr is not None:
        atr_pct = atr / close * 100
        if atr_pct < 1.0:
            factors.append({"name": "Volatility (ATR)", "value": f"{atr_pct:.2f}% of price", "verdict": "bad", "note": "Very tight range -- unlikely to move enough intraday to clear costs/slippage."})
            score -= 15
        elif atr_pct > 8.0:
            factors.append({"name": "Volatility (ATR)", "value": f"{atr_pct:.2f}% of price", "verdict": "caution", "note": "Very wide range -- tradeable but stops need to be wide, raising risk per trade."})
            score += 5
        else:
            factors.append({"name": "Volatility (ATR)", "value": f"{atr_pct:.2f}% of price", "verdict": "good", "note": "Enough daily range to work with."})
            score += 15
    else:
        atr_pct = None

    # 2. Participation -- today's/latest volume vs its own 20-day average.
    # Thin volume means wide spreads and hard exits at the price you want.
    if volume is not None and volume_sma20:
        vol_ratio = volume / volume_sma20
        if vol_ratio >= 1.2:
            factors.append({"name": "Volume vs 20d avg", "value": f"{vol_ratio:.2f}x", "verdict": "good", "note": "Above-average participation -- easier to enter/exit without moving the price."})
            score += 15
        elif vol_ratio < 0.7:
            factors.append({"name": "Volume vs 20d avg", "value": f"{vol_ratio:.2f}x", "verdict": "bad", "note": "Below-average participation -- expect wider spreads and slippage on exit."})
            score -= 15
        else:
            factors.append({"name": "Volume vs 20d avg", "value": f"{vol_ratio:.2f}x", "verdict": "neutral", "note": "Roughly normal participation."})
    else:
        vol_ratio = None

    # 3. Directional clarity -- ADX. A same-day round trip is easier to time
    # when there's an actual trend to ride rather than pure chop.
    direction = None
    if adx is not None:
        if adx >= 25:
            direction = "up" if (plus_di or 0) > (minus_di or 0) else "down"
            factors.append({"name": "Trend strength (ADX)", "value": f"{adx:.0f} ({direction})", "verdict": "good", "note": f"Trending {direction} with conviction -- momentum entries have a real trend behind them."})
            score += 15
        elif adx < 15:
            factors.append({"name": "Trend strength (ADX)", "value": f"{adx:.0f}", "verdict": "bad", "note": "Weak/no trend -- price is chopping sideways, harder to time a directional intraday move."})
            score -= 10
        else:
            factors.append({"name": "Trend strength (ADX)", "value": f"{adx:.0f}", "verdict": "neutral", "note": "Mild trend, no strong conviction either way."})

    # 4. Overextension -- RSI. Not disqualifying, but chasing an extreme
    # print raises the odds of a same-day reversal against you.
    if rsi is not None:
        if rsi >= 80 or rsi <= 20:
            factors.append({"name": "RSI (14)", "value": f"{rsi:.0f}", "verdict": "caution", "note": "Overbought/oversold extreme -- momentum is strong but a sharp intraday reversal is a real risk."})
            score -= 5
        elif 40 <= rsi <= 65:
            factors.append({"name": "RSI (14)", "value": f"{rsi:.0f}", "verdict": "good", "note": "Room to run in either direction without being stretched."})
            score += 5
        else:
            factors.append({"name": "RSI (14)", "value": f"{rsi:.0f}", "verdict": "neutral", "note": "Leaning but not extreme."})

    # 5. Momentum confirmation -- MACD histogram sign, cross-checked against
    # ADX's directional read above.
    if macd_hist is not None:
        macd_dir = "bullish" if macd_hist > 0 else "bearish"
        agrees = direction is not None and ((macd_dir == "bullish") == (direction == "up"))
        if adx is not None and adx >= 20 and not agrees:
            factors.append({"name": "MACD histogram", "value": f"{macd_dir} ({macd_hist:+.2f})", "verdict": "caution", "note": "Disagrees with the ADX directional read -- momentum may be turning, mixed signal."})
            score -= 5
        else:
            factors.append({"name": "MACD histogram", "value": f"{macd_dir} ({macd_hist:+.2f})", "verdict": "neutral", "note": "Current momentum direction."})

    # 6. Squeeze check -- Bollinger Band width. A tight squeeze often
    # precedes a breakout but offers little to trade *right now*.
    if bb_upper is not None and bb_lower is not None and bb_mid:
        bb_width_pct = (bb_upper - bb_lower) / bb_mid * 100
        if bb_width_pct < 3.0:
            factors.append({"name": "Bollinger Band width", "value": f"{bb_width_pct:.1f}%", "verdict": "caution", "note": "Bands are squeezed -- low current volatility, watch for a breakout rather than trading the range now."})
        else:
            factors.append({"name": "Bollinger Band width", "value": f"{bb_width_pct:.1f}%", "verdict": "neutral", "note": "Normal band width."})

    # 7. Position vs VWAP -- the reference day traders use for intraday bias.
    if close and vwap_last:
        vwap_side = "above" if close >= vwap_last else "below"
        factors.append({"name": "Price vs VWAP", "value": f"{vwap_side} VWAP", "verdict": "neutral", "note": f"Trading {vwap_side} the volume-weighted average price -- a common intraday bullish/bearish bias marker."})

    # 8. Real order-book pressure, if Kite is configured -- the strongest
    # signal here since it's actual live bid/ask interest, not derived.
    if buy_pct is not None and sell_pct is not None:
        imbalance = buy_pct - sell_pct
        if abs(imbalance) >= 30:
            side = "buy" if imbalance > 0 else "sell"
            factors.append({"name": "Order-book buy/sell", "value": f"{buy_pct:.0f}% buy / {sell_pct:.0f}% sell", "verdict": "good", "note": f"Strong {side}-side imbalance in live order book -- real near-term pressure, not just a chart pattern."})
            score += 15
        else:
            factors.append({"name": "Order-book buy/sell", "value": f"{buy_pct:.0f}% buy / {sell_pct:.0f}% sell", "verdict": "neutral", "note": "Roughly balanced order book -- no strong near-term pressure either way."})

    score = max(0.0, min(100.0, score))
    if score >= 65:
        label, css = "Favorable for intraday", "good"
    elif score >= 40:
        label, css = "Caution / mixed signals", "caution"
    else:
        label, css = "Not ideal for intraday", "bad"

    return {
        "score": round(score, 0),
        "label": label,
        "css": css,
        "factors": factors,
        "atr_pct": round(atr_pct, 2) if atr_pct is not None else None,
        "volume_ratio": round(vol_ratio, 2) if vol_ratio is not None else None,
    }


def _slope_over(values: list, lookback: int):
    """Change from `lookback` bars ago to the latest valid value -- a cheap
    trend-direction read (positive = rising, negative = falling) used for the
    OBV-divergence check below. Returns None if there isn't enough history."""
    valid = [v for v in values if v is not None]
    if len(valid) < lookback + 1:
        return None
    return valid[-1] - valid[-1 - lookback]


def compute_time_of_day_rvol(multi_day_df: pd.DataFrame, lookback_days: int = 20):
    """Relative volume against the historical average for the SAME 5-min
    time-of-day slot over the preceding `lookback_days` sessions -- NOT a
    blanket rolling average. Indian markets have strong intraday volume
    seasonality (9:15-9:20 naturally trades far more than 11:00-11:05), so
    comparing this bar's volume against a simple N-bar moving average
    conflates "this slot is always busy" with "something unusual is
    happening right now". This is the actual RVOL a trader means.

    `multi_day_df` must span MULTIPLE trading days (e.g. get_intraday_ohlc
    with period='1mo', not '1d') -- returns the RVOL for the latest bar
    only (today's most recent bar), or None if there isn't at least one
    prior session with data in the same slot. Bands (not enforced here,
    just the reference used elsewhere in this module): <1.2 weak,
    1.2-1.5 normal/elevated, 1.5-2.0 strong, >2.0 very strong -- illustrative
    starting points, not backtested."""
    if multi_day_df is None or multi_day_df.empty or "volume" not in multi_day_df.columns:
        return None

    idx = multi_day_df.index
    dates = idx.normalize()
    today = dates.max()
    slots = idx.strftime("%H:%M")

    tmp = pd.DataFrame({"volume": multi_day_df["volume"].to_numpy(), "date": dates, "slot": slots}, index=idx)
    prior = tmp[tmp["date"] < today]
    if prior.empty:
        return None

    recent_dates = sorted(prior["date"].unique())[-lookback_days:]
    prior = prior[prior["date"].isin(recent_dates)]

    current_slot = slots[-1]
    baseline = prior.loc[prior["slot"] == current_slot, "volume"]
    if baseline.empty or baseline.mean() <= 0:
        return None

    current_volume = float(multi_day_df["volume"].iloc[-1])
    return current_volume / float(baseline.mean())


def compute_time_of_day_avg_rate(multi_day_df: pd.DataFrame, lookback_days: int = 10, window_minutes: int = 30):
    """Volume-PER-SECOND in a +/- window_minutes window AROUND THE CURRENT
    TIME OF DAY (the latest bar's time-of-day, i.e. whenever this is
    actually called), from the preceding `lookback_days` sessions -- a
    baseline for live spike detection whenever there isn't yet enough of
    TODAY's own history to compute a trustworthy today's-average (early in
    the session, or any time today's tick buffer is short -- e.g. right
    after a service restart wipes the in-memory tick history, no matter
    what time of day that happens to be).

    Must be time-of-day matched, not just "any prior-day average": NSE
    volume has strong intraday seasonality (the opening hour trades far
    heavier than midday), so comparing a live reading anchored on the WRONG
    time slot -- e.g. falling back to an opening-hour average at 1pm --
    produces a baseline that has nothing to do with what's normal for the
    stock right now, and can make ordinary midday trading look like a
    "fresh spike" simply because it doesn't look like the opening rush.

    Days whose windowed volume is itself a clear outlier (e.g. an
    earnings/news day) are EXCLUDED before averaging -- a "normal day"
    baseline that's partly built out of an actual spike day isn't a normal
    baseline. A day only counts as an outlier once there are enough prior
    days to judge it against (>= 4); with fewer, every day is kept as-is.

    Returns (mean_rate, std_rate) -- the "flat line with noise" baseline:
    mean is the typical rate for this time of day, std is how much it
    naturally wobbles day-to-day. A genuine spike is one that clearly
    breaks out above mean + k*std, not just anything above a flat multiple
    of the mean -- a fixed multiple fires on ordinary jitter for a stock
    whose normal trading is itself noisy, and is too strict for a stock
    that normally trades dead flat. std_rate is 0.0 if there's only one
    day's data to compare against. Returns (None, None) if there's no
    prior-day history in that window."""
    if multi_day_df is None or multi_day_df.empty or "volume" not in multi_day_df.columns:
        return None, None

    idx = multi_day_df.index
    dates = idx.normalize()
    today = dates.max()
    times = idx.strftime("%H:%M")

    now_time = idx[-1]
    window_start = (now_time - pd.Timedelta(minutes=window_minutes)).strftime("%H:%M")
    window_end = (now_time + pd.Timedelta(minutes=window_minutes)).strftime("%H:%M")

    tmp = pd.DataFrame({"volume": multi_day_df["volume"].to_numpy(), "date": dates, "time": times}, index=idx)
    prior = tmp[tmp["date"] < today]
    if prior.empty:
        return None, None

    recent_dates = sorted(prior["date"].unique())[-lookback_days:]
    prior = prior[prior["date"].isin(recent_dates)]
    window = prior[(prior["time"] >= window_start) & (prior["time"] < window_end)]
    if window.empty:
        return None, None

    per_day_volume = window.groupby("date")["volume"].sum()
    if per_day_volume.empty or per_day_volume.mean() <= 0:
        return None, None

    if len(per_day_volume) >= 4:
        median_volume = per_day_volume.median()
        normal_days = per_day_volume[per_day_volume <= median_volume * 2.5]
        if not normal_days.empty:
            per_day_volume = normal_days

    window_seconds = window_minutes * 2 * 60
    mean_rate = float(per_day_volume.mean()) / window_seconds
    std_rate = float(per_day_volume.std()) / window_seconds if len(per_day_volume) >= 2 else 0.0
    if pd.isna(std_rate):
        std_rate = 0.0
    return mean_rate, std_rate


def rvol_label(rvol: float) -> str:
    """Plain-language band for a relative-volume reading -- illustrative
    cutoffs, not backtested."""
    if rvol is None:
        return "unknown"
    if rvol < 1.2:
        return "weak"
    if rvol < 1.5:
        return "normal/elevated"
    if rvol < 2.0:
        return "strong"
    return "very strong"


def evaluate_sell_triggers(payload: dict, target_price: float = None, stop_loss_price: float = None) -> list:
    """Concrete, explainable exit rules for a swing position -- each is
    checked independently and returns its own reason when active, so a
    notification (or the chart page) can say exactly why. Any ONE firing is
    treated as a real signal to reassess/exit; waiting for all of them to
    align before acting is how a swing trade gives back most of its gain."""
    close = _last_valid(payload["close"])
    sma50 = _last_valid(payload["sma50"])
    rsi = _last_valid(payload["rsi14"])
    adx = _last_valid(payload["adx14"])

    triggers = []

    if close is not None and sma50 is not None and close < sma50:
        triggers.append({
            "label": "Trend break",
            "detail": f"Price (Rs {close:.2f}) closed below the 50-day average (Rs {sma50:.2f}) -- "
                      f"the swing-trend structure this position was based on is broken.",
        })

    if rsi is not None and adx is not None and rsi < 45 and adx < 20:
        triggers.append({
            "label": "Momentum and strength both faded",
            "detail": f"RSI ({rsi:.0f}) has dropped below 45 and ADX ({adx:.0f}) below 20 -- the bullish "
                      f"momentum and trend strength the entry relied on are both gone.",
        })

    obv_slope = _slope_over(payload["obv"], 10)
    price_slope = _slope_over(payload["close"], 10)
    if obv_slope is not None and price_slope is not None and price_slope >= 0 and obv_slope < 0:
        triggers.append({
            "label": "Bearish OBV divergence",
            "detail": "Price has held flat or risen over the last 10 sessions while OBV has fallen -- volume "
                      "flow is diverging from price, a classic quiet-distribution warning.",
        })

    if target_price is not None and close is not None and close >= target_price:
        triggers.append({
            "label": "Target reached",
            "detail": f"Price (Rs {close:.2f}) has reached or passed the target (Rs {target_price:.2f}).",
        })

    if stop_loss_price is not None and close is not None and close <= stop_loss_price:
        triggers.append({
            "label": "Stop-loss hit",
            "detail": f"Price (Rs {close:.2f}) has fallen to or through the stop-loss (Rs {stop_loss_price:.2f}).",
        })

    return triggers


def swing_trade_verdict(payload: dict, target_price: float = None, stop_loss_price: float = None) -> dict:
    """Multi-day swing-trade read combining the indicators already on the
    chart into the standard "trend + momentum + volume + volume-flow +
    trend-strength" checklist: price/SMA50 above SMA200 (structure), RSI in
    a healthy (not overbought) band, volume above its 20-day average
    (participation), OBV rising (accumulation), and ADX>=25 with +DI>-DI
    (real directional strength) -- not a forecast, a read of whether this
    setup has the conviction a swing entry needs. Deliberately doesn't use
    every indicator on the chart at once (MACD/Stochastic/Bollinger overlap
    with these) -- more indicators agreeing isn't more signal, just more
    correlated noise."""
    close = _last_valid(payload["close"])
    sma50 = _last_valid(payload["sma50"])
    sma200 = _last_valid(payload["sma200"])
    rsi = _last_valid(payload["rsi14"])
    adx = _last_valid(payload["adx14"])
    plus_di = _last_valid(payload["plus_di"])
    minus_di = _last_valid(payload["minus_di"])
    volume = _last_valid(payload["volume"])
    volume_sma20 = _last_valid(payload["volume_sma20"])

    trend_up = close is not None and sma50 is not None and sma200 is not None and close > sma200 and sma50 > sma200
    momentum_ok = rsi is not None and 45 <= rsi <= 70
    volume_ok = volume is not None and volume_sma20 is not None and volume_sma20 > 0 and volume >= volume_sma20
    obv_slope = _slope_over(payload["obv"], 10)
    obv_rising = obv_slope is not None and obv_slope > 0
    strength_ok = adx is not None and adx >= 25 and plus_di is not None and minus_di is not None and plus_di > minus_di

    checklist = [
        {"label": "Price > SMA 200 and SMA 50 > SMA 200 (bullish long-term structure)", "pass": bool(trend_up)},
        {"label": "RSI 14 between 45-70 (healthy bullish momentum, not overbought)", "pass": bool(momentum_ok)},
        {"label": "Volume >= its 20-day average (real participation)", "pass": bool(volume_ok)},
        {"label": "OBV rising over the last 10 sessions (accumulation, not distribution)", "pass": bool(obv_rising)},
        {"label": "ADX >= 25 with +DI > -DI (trending up with real strength)", "pass": bool(strength_ok)},
    ]
    passed = sum(1 for c in checklist if c["pass"])
    total = len(checklist)

    if not trend_up:
        verdict, css = "AVOID", "bad"
        reason = ("No bullish long-term structure (price and/or SMA 50 aren't above SMA 200) -- this doesn't "
                   "qualify as a swing buy regardless of the other factors.")
    elif passed >= 4:
        verdict, css = "BUY", "good"
        reason = (f"{passed}/{total} factors confirm: bullish trend structure backed by real volume, rising "
                   f"OBV, and trend strength -- a well-supported setup, not just one indicator in isolation.")
    elif passed >= 2:
        verdict, css = "WATCH", "caution"
        reason = (f"Bullish structure is intact, but only {passed}/{total} confirming factors are in place -- "
                   f"volume/OBV/momentum/strength haven't lined up yet. Wait for more alignment before entering.")
    else:
        verdict, css = "AVOID", "bad"
        reason = (f"Only {passed}/{total} factors confirm -- not enough conviction for a swing entry even "
                   f"though the long-term trend is technically up.")

    return {
        "verdict": verdict,
        "css": css,
        "reason": reason,
        "checklist": checklist,
        "passed": passed,
        "total": total,
        "holding_period": ("Typical swing horizon: 5-10 trading days, or until a sell trigger below fires -- "
                            "whichever comes first. If held past ~15 trading days without a clear continuation, "
                            "re-run this checklist rather than assuming the original setup still holds."),
        "sell_triggers": evaluate_sell_triggers(payload, target_price, stop_loss_price),
    }


def swing_indicator_score(payload: dict):
    """Continuous (-1..1) pure-technical score for RANKING stocks against
    each other on the swing framework -- SMA20/50/200 alignment, MACD, RSI,
    ADX+DI, OBV, Volume. No sentiment/news/institutional-flow/ML data goes
    into this at all, by design; it's meant to answer "which setups look
    best on price/volume/trend alone", separately from the composite score
    used elsewhere in the app. Returns None if there isn't enough history
    (needs SMA200, so ~200+ trading days)."""
    close = _last_valid(payload["close"])
    sma20 = _last_valid(payload["sma20"])
    sma50 = _last_valid(payload["sma50"])
    sma200 = _last_valid(payload["sma200"])
    rsi = _last_valid(payload["rsi14"])
    adx = _last_valid(payload["adx14"])
    plus_di = _last_valid(payload["plus_di"])
    minus_di = _last_valid(payload["minus_di"])
    macd_hist = _last_valid(payload["macd_hist"])
    volume = _last_valid(payload["volume"])
    volume_sma20 = _last_valid(payload["volume_sma20"])
    obv_slope = _slope_over(payload["obv"], 10)

    required = (close, sma20, sma50, sma200, rsi, adx, plus_di, minus_di, macd_hist, volume, volume_sma20)
    if any(v is None for v in required) or obv_slope is None or not volume_sma20:
        return None

    if close > sma20 > sma50 > sma200:
        trend = 1.0
    elif close > sma50 > sma200:
        trend = 0.6
    elif close > sma200:
        trend = 0.3
    elif close < sma20 < sma50 < sma200:
        trend = -1.0
    elif close < sma50 < sma200:
        trend = -0.6
    elif close < sma200:
        trend = -0.3
    else:
        trend = 0.0

    momentum = float(np.clip((rsi - 50) / 30, -1, 1))
    macd_component = float(np.tanh(macd_hist / max(abs(close) * 0.005, 0.01)))
    strength = float(np.tanh((adx - 20) / 20) * (1 if plus_di > minus_di else -1))
    volume_component = float(np.clip(volume / volume_sma20 - 1, -1, 1))
    obv_component = float(np.tanh(obv_slope / max(volume_sma20 * 5, 1)))

    score = (
        0.30 * trend + 0.15 * momentum + 0.15 * macd_component
        + 0.15 * strength + 0.15 * obv_component + 0.10 * volume_component
    )
    score = float(np.clip(score, -1, 1))

    if score >= 0.4:
        label = "Bullish swing setup"
    elif score <= -0.4:
        label = "Bearish swing setup"
    else:
        label = "Neutral / no clear setup"

    return {"score": round(score, 3), "label": label, "close": close}


def intraday_indicator_score(payload: dict, rvol_tod: float = None):
    """Continuous (-1..1) pure-technical score for RANKING stocks on the
    intraday framework -- price vs VWAP, Volume, EMA12/26, RSI, ADX+DI,
    Stochastic, and real recent (last 15-min, i.e. 3 bars) momentum.

    Requires `payload` to be built from actual intraday bars (5-min), not
    daily bars -- daily-bar VWAP/RSI/EMA describe the whole fetched window,
    not "right now", and can look bullish on paper for a stock that's
    actually rolling over in the current session. The 15-min-momentum check
    below exists specifically to catch and veto that mismatch. `rvol_tod`
    (see compute_time_of_day_rvol) is preferred over the blunter
    volume-vs-20-bar-average when supplied. Returns None if there isn't
    enough history."""
    close = _last_valid(payload["close"])
    vwap_last = _last_valid(payload["vwap"])
    ema12 = _last_valid(payload["ema12"])
    ema26 = _last_valid(payload["ema26"])
    rsi = _last_valid(payload["rsi14"])
    adx = _last_valid(payload["adx14"])
    plus_di = _last_valid(payload["plus_di"])
    minus_di = _last_valid(payload["minus_di"])
    stoch_k = _last_valid(payload["stoch_k"])
    volume = _last_valid(payload["volume"])
    volume_sma20 = _last_valid(payload["volume_sma20"])

    required = (close, vwap_last, ema12, ema26, rsi, adx, volume, volume_sma20)
    if any(v is None for v in required) or not volume_sma20:
        return None

    # Real recent momentum -- last 3 bars = last 15 min on a 5-min series.
    mom_15m_abs = _slope_over(payload["close"], 3)
    mom_15m_pct = (mom_15m_abs / close) if (mom_15m_abs is not None and close) else None
    mom_component = float(np.tanh(mom_15m_pct * 150)) if mom_15m_pct is not None else 0.0

    vwap_component = 1.0 if close > vwap_last else -1.0
    ema_component = 1.0 if ema12 > ema26 else -1.0
    momentum = float(np.clip((rsi - 50) / 30, -1, 1))
    strength = 0.0
    if plus_di is not None and minus_di is not None:
        strength = float(np.tanh((adx - 20) / 20) * (1 if plus_di > minus_di else -1))
    rvol = rvol_tod if rvol_tod is not None else (volume / volume_sma20)
    volume_component = float(np.clip(rvol - 1, -1, 1))
    stoch_component = float(np.clip((stoch_k - 50) / 40, -1, 1)) if stoch_k is not None else 0.0

    score = (
        0.20 * vwap_component + 0.15 * ema_component + 0.15 * momentum
        + 0.15 * strength + 0.10 * volume_component + 0.10 * stoch_component + 0.15 * mom_component
    )
    score = float(np.clip(score, -1, 1))

    # Veto: don't call something a "bullish setup" if it's actively moving
    # down right now (or vice versa) -- a stale/lagging read that disagrees
    # with the last 15 minutes is exactly the false-positive this framework
    # exists to catch, not something to rank as a top pick.
    if mom_15m_pct is not None:
        if score > 0 and mom_15m_pct < -0.001:
            score = min(score, 0.0)
        elif score < 0 and mom_15m_pct > 0.001:
            score = max(score, 0.0)

    if score >= 0.4:
        label = "Bullish intraday setup"
    elif score <= -0.4:
        label = "Bearish intraday setup"
    else:
        label = "Neutral / no clear setup"

    return {"score": round(score, 3), "label": label, "close": close}


def intraday_trade_verdict(payload: dict, rvol_tod: float = None) -> dict:
    """Plain-language BUY/SELL/AVOID report for the chart page, built from
    real same-day 5-min bars (`payload` MUST come from intraday data, not
    daily -- see intraday_indicator_score's docstring for why that matters).
    Unlike intraday_indicator_score (a continuous score for ranking many
    stocks against each other), this is a single-stock report: a plain
    verdict, a short reason in plain English, a simple checklist, and actual
    entry/target/stop-loss numbers -- not just a score. `rvol_tod` (see
    compute_time_of_day_rvol) is preferred over the blunter
    volume-vs-20-bar-average when supplied."""
    close = _last_valid(payload["close"])
    vwap_last = _last_valid(payload["vwap"])
    ema12 = _last_valid(payload["ema12"])
    ema26 = _last_valid(payload["ema26"])
    rsi = _last_valid(payload["rsi14"])
    adx = _last_valid(payload["adx14"])
    plus_di = _last_valid(payload["plus_di"])
    minus_di = _last_valid(payload["minus_di"])
    stoch_k = _last_valid(payload["stoch_k"])
    stoch_d = _last_valid(payload["stoch_d"])
    volume = _last_valid(payload["volume"])
    volume_sma20 = _last_valid(payload["volume_sma20"])
    atr_last = _last_valid(payload["atr14"])

    if close is None or vwap_last is None:
        return None

    mom_15m_abs = _slope_over(payload["close"], 3)  # 3 bars = 15 min on a 5-min series
    mom_15m_pct = (mom_15m_abs / close * 100) if (mom_15m_abs is not None and close) else None

    checks = []  # (label, is_bullish_or_None, plain_text)
    bull, bear = 0, 0

    if close > vwap_last:
        bull += 1; checks.append({"pass": True, "text": f"Price (₹{close:.2f}) is above VWAP (₹{vwap_last:.2f}) — buyers are in control today."})
    else:
        bear += 1; checks.append({"pass": False, "text": f"Price (₹{close:.2f}) is below VWAP (₹{vwap_last:.2f}) — sellers are in control today."})

    if mom_15m_pct is not None:
        if mom_15m_pct > 0.05:
            bull += 1; checks.append({"pass": True, "text": f"Moving up over the last 15 minutes ({mom_15m_pct:+.2f}%)."})
        elif mom_15m_pct < -0.05:
            bear += 1; checks.append({"pass": False, "text": f"Moving down over the last 15 minutes ({mom_15m_pct:+.2f}%)."})
        else:
            checks.append({"pass": None, "text": f"Flat over the last 15 minutes ({mom_15m_pct:+.2f}%) — no clear direction right now."})

    if ema12 is not None and ema26 is not None:
        if ema12 > ema26:
            bull += 1; checks.append({"pass": True, "text": "Short-term trend (EMA12/26) is pointing up."})
        else:
            bear += 1; checks.append({"pass": False, "text": "Short-term trend (EMA12/26) is pointing down."})

    if rsi is not None:
        if rsi > 55:
            bull += 1; checks.append({"pass": True, "text": f"Momentum is bullish (RSI {rsi:.0f})."})
        elif rsi < 45:
            bear += 1; checks.append({"pass": False, "text": f"Momentum is bearish (RSI {rsi:.0f})."})
        else:
            checks.append({"pass": None, "text": f"Momentum is neutral (RSI {rsi:.0f})."})

    if adx is not None and plus_di is not None and minus_di is not None:
        if adx >= 20 and plus_di > minus_di:
            bull += 1; checks.append({"pass": True, "text": f"Trend is strong and pointing up (ADX {adx:.0f})."})
        elif adx >= 20 and minus_di > plus_di:
            bear += 1; checks.append({"pass": False, "text": f"Trend is strong and pointing down (ADX {adx:.0f})."})
        else:
            checks.append({"pass": None, "text": f"No strong trend right now (ADX {adx:.0f}) — choppy, harder to trust a direction."})

    if stoch_k is not None and stoch_d is not None:
        if stoch_k > stoch_d and stoch_k < 80:
            bull += 1; checks.append({"pass": True, "text": "Stochastic confirms upward momentum."})
        elif stoch_k < stoch_d and stoch_k > 20:
            bear += 1; checks.append({"pass": False, "text": "Stochastic confirms downward momentum."})
        else:
            checks.append({"pass": None, "text": "Stochastic is at an extreme — momentum may be about to reverse."})

    vol_ratio = rvol_tod if rvol_tod is not None else ((volume / volume_sma20) if (volume is not None and volume_sma20) else None)
    if vol_ratio is not None:
        kind = "vs the same time-of-day slot" if rvol_tod is not None else "vs its recent average"
        if vol_ratio >= 1.5:
            checks.append({"pass": True, "text": f"Relative volume is {vol_ratio:.1f}x ({rvol_label(vol_ratio)}) {kind} — real participation behind this move."})
        elif vol_ratio < 0.7:
            checks.append({"pass": False, "text": f"Relative volume is only {vol_ratio:.1f}x {kind} — thin, be cautious of the move reversing."})
        else:
            checks.append({"pass": None, "text": f"Relative volume is {vol_ratio:.1f}x ({rvol_label(vol_ratio)}) {kind}."})

    total_signal = bull + bear
    if total_signal == 0:
        verdict, css, headline = "AVOID", "bad", "Not enough signal either way — sit this one out."
    elif bull >= 4 and bull > bear:
        verdict, css, headline = "BUY", "good", f"{bull} of {total_signal} signals agree — bullish setup right now."
    elif bear >= 4 and bear > bull:
        verdict, css, headline = "SELL", "bad", f"{bear} of {total_signal} signals agree — bearish setup right now."
    elif bull > bear:
        verdict, css, headline = "WATCH (leaning up)", "caution", f"Leaning bullish ({bull} vs {bear}) but not strong enough to act on yet."
    elif bear > bull:
        verdict, css, headline = "WATCH (leaning down)", "caution", f"Leaning bearish ({bear} vs {bull}) but not strong enough to act on yet."
    else:
        verdict, css, headline = "AVOID", "bad", "Signals are mixed/conflicting — no clear direction."

    # Simple, real entry/target/stop -- sized off the stock's own recent
    # intraday range (ATR on 5-min bars), same 1.5x-target/1x-stop convention
    # used for the swing report and the daily pipeline's own targets.
    entry = target = stop = None
    if verdict in ("BUY", "SELL") and atr_last:
        entry = close
        if verdict == "BUY":
            target = close + 1.5 * atr_last
            stop = close - 1.0 * atr_last
        else:
            target = close - 1.5 * atr_last
            stop = close + 1.0 * atr_last

    return {
        "verdict": verdict,
        "css": css,
        "headline": headline,
        "checks": checks,
        "entry": entry,
        "target": target,
        "stop": stop,
        "exit_note": "Square off by 3:30 PM IST regardless of target/stop — don't carry an intraday position overnight.",
    }


def market_pressure_score(payload: dict, buy_pct: float = None, sell_pct: float = None, sentiment_score: float = None, rvol_tod: float = None):
    """0-100 composite 'Market Pressure Score' -- how hard price/volume (and
    now news sentiment -- what traders/coverage are actually saying about
    this name, not just its chart) are pushing in one direction right now,
    as a single headline number instead of a table of separate readings.

    Components (of the ones this app currently has real data for):
      - Price momentum   (0-25): recent price slope + RSI position
      - Relative volume   (0-20): today's/this-bar's volume vs its own recent average (RVOL)
      - Breakout strength (0-20): where price sits inside its Bollinger Bands
      - Order-flow pressure (0-15): real buy/sell order-book % if available
        (Kite), else ADX+DI direction as a fallback proxy
      - News sentiment    (0-15): finance-lexicon sentiment from today's
        matched news coverage (signals/sentiment.py) -- neutral (half marks)
        if no news matched this ticker today, not zero, since no coverage
        isn't the same as bad coverage.
      - VWAP bias          (0-5): above/below the volume-weighted average

    Sector strength and F&O open-interest confirmation are still NOT
    included -- this app has no sector classification or per-stock F&O feed
    wired into the chart page.

    Backtested (see backtest/pressure_backtest.py, results at
    /backtest/pressure) at two scales, both as of 2026-08-16: a first pass
    on 40 liquid NSE names (13,033 samples) found ~zero correlation between
    score and 30/60-min forward return (0.012). Re-run on the FULL NSE
    universe (443,747 samples, ~1,700 stocks after the price-band filter) --
    a far more powered test -- the correlation is small but clearly
    NEGATIVE (-0.028 at 60min), and the bucket breakdown is monotonically
    inverted from what the label implies: Strong bearish (<30) averaged
    -0.002% over the next 60min, worsening steadily through Neutral
    (-0.051%) to Strong bullish (80+) at -0.223% -- the HIGHEST scores had
    the WORST forward returns. Plausible read: a "Strong bullish pressure"
    reading looks more like short-term exhaustion/overextension than
    genuine continuation. This backtest runs order-flow and sentiment in
    their documented fallback/neutral modes (no historical order-book or
    news data available for a walk-forward test), so it validates the
    momentum/RVOL/breakout/VWAP core (75 of the 100 points) rather than the
    full live blend. Despite this, the score is still NOT flipped into a
    contrarian trade trigger anywhere in this app (a deliberate, deliberately
    conservative choice, not an oversight) -- treat it as a descriptive
    snapshot of current conditions, with a real but not-yet-actioned inverse
    relationship to what happens next. See breakout_confirmation_signal for
    the one component of this app with an actual trade-trigger backtest.
    Works on either daily or intraday `payload` (whatever the caller
    fetched)."""
    close = _last_valid(payload["close"])
    if close is None:
        return None

    rsi = _last_valid(payload["rsi14"])
    volume = _last_valid(payload["volume"])
    volume_sma20 = _last_valid(payload["volume_sma20"])
    adx = _last_valid(payload["adx14"])
    plus_di = _last_valid(payload["plus_di"])
    minus_di = _last_valid(payload["minus_di"])
    bb_upper = _last_valid(payload["bb_upper"])
    bb_lower = _last_valid(payload["bb_lower"])
    vwap_last = _last_valid(payload["vwap"])
    atr_last = _last_valid(payload["atr14"])

    # 1. Price momentum (0-25) -- recent slope (last 3 bars, whatever the
    # bar size is) blended with RSI position.
    mom_slope = _slope_over(payload["close"], 3)
    mom_pct = (mom_slope / close) if (mom_slope is not None and close) else 0.0
    slope_score = 12.5 + 12.5 * float(np.tanh(mom_pct * 20))
    momentum = slope_score if rsi is None else 0.5 * slope_score + 0.5 * (rsi / 100 * 25)
    momentum = float(np.clip(momentum, 0, 25))

    # 2. Relative volume / RVOL (0-20) -- 3x+ its own time-of-day average
    # (or blanket recent average, if that's all that's available) = full marks.
    rvol = rvol_tod if rvol_tod is not None else ((volume / volume_sma20) if (volume is not None and volume_sma20) else None)
    rel_volume = float(np.clip(rvol / 3 * 20, 0, 20)) if rvol is not None else 10.0

    # 3. Breakout strength (0-20) -- position inside the Bollinger Bands
    # (0 = at the lower band, 20 = at/through the upper band).
    if bb_upper is not None and bb_lower is not None and bb_upper != bb_lower:
        band_pos = (close - bb_lower) / (bb_upper - bb_lower)
        breakout = float(np.clip(band_pos * 20, 0, 20))
    else:
        breakout = 10.0

    # 4. Order-flow pressure (0-15) -- real order-book split if available,
    # else ADX+DI direction/strength as a fallback.
    if buy_pct is not None and sell_pct is not None:
        order_flow = float(np.clip(buy_pct / 100 * 15, 0, 15))
    elif adx is not None and plus_di is not None and minus_di is not None:
        direction = 1 if plus_di > minus_di else -1
        strength = float(np.clip((adx - 15) / 25, 0, 1))
        order_flow = float(np.clip(7.5 + direction * strength * 7.5, 0, 15))
    else:
        order_flow = 7.5

    # 5. News sentiment (0-15) -- what traders/coverage are actually saying
    # about this name today (signals/sentiment.py, roughly [-1,1]). Neutral
    # (half marks) when nothing matched today, not zero -- no news isn't bad news.
    if sentiment_score is not None:
        news_sentiment = float(np.clip((sentiment_score + 1) / 2 * 15, 0, 15))
    else:
        news_sentiment = 7.5

    # 6. VWAP bias (0-5) -- stands in for the sector-strength/F&O slots this
    # app can't fill yet, just enough to keep the total meaningful out of 100.
    vwap_bias = 5.0 if (vwap_last and close > vwap_last) else (0.0 if vwap_last else 2.5)

    components = {
        "momentum": momentum, "rvol": rel_volume, "breakout": breakout,
        "order_flow": order_flow, "sentiment": news_sentiment, "vwap_bias": vwap_bias,
    }
    total = float(np.clip(sum(components.values()), 0, 100))

    if total >= 80:
        label, emoji, css = "Strong bullish pressure", "\U0001F525", "good"
    elif total >= 65:
        label, emoji, css = "Bullish", "\U0001F7E2", "good"
    elif total >= 45:
        label, emoji, css = "Neutral", "\U0001F7E1", "caution"
    elif total >= 30:
        label, emoji, css = "Bearish", "\U0001F7E0", "caution"
    else:
        label, emoji, css = "Strong bearish pressure", "\U0001F534", "bad"

    # Entry/target/stop off the stock's own ATR, same 1.5x-target/1x-stop
    # convention used everywhere else in this app (breakout_confirmation_signal,
    # signals/scoring.py) -- only meaningful for a bullish (>=65) read; a
    # neutral/bearish pressure score has no long trade plan to offer.
    entry = target = stop = None
    if total >= 65 and atr_last:
        entry = close
        stop = close - 1.0 * atr_last
        target = close + 1.5 * atr_last

    return {
        "total": round(total, 1),
        "label": label,
        "emoji": emoji,
        "css": css,
        "close": close,
        "components": {k: round(v, 1) for k, v in components.items()},
        "max_components": {"momentum": 25, "rvol": 20, "breakout": 20, "order_flow": 15, "sentiment": 15, "vwap_bias": 5},
        "rvol": round(rvol, 2) if rvol is not None else None,
        "entry": round(entry, 2) if entry is not None else None,
        "target": round(target, 2) if target is not None else None,
        "stop": round(stop, 2) if stop is not None else None,
    }


def _bucket_extremes(values_high: list, values_low: list, bucket_size: int = 3):
    """Groups 5-min high/low series into `bucket_size`-bar buckets (default
    3 -> approximates 15-min bars from 5-min data without needing a
    timestamp-aware resample). Returns (bucket_highs, bucket_lows), oldest
    first; the final bucket may still be partially formed."""
    bucket_highs, bucket_lows = [], []
    n = len(values_high)
    for i in range(0, n, bucket_size):
        chunk_h, chunk_l = values_high[i:i + bucket_size], values_low[i:i + bucket_size]
        if chunk_h:
            bucket_highs.append(max(chunk_h))
            bucket_lows.append(min(chunk_l))
    return bucket_highs, bucket_lows


BREAKOUT_SIGNAL_VERSION = "v2-min-rr"  # bump whenever the check set/verdict logic changes -- lets the
                                        # backtest segment trades by which ruleset actually produced them,
                                        # instead of silently mixing results from two different strategies.


def breakout_confirmation_signal(payload: dict, lookback: int = 20, daily_trend_bullish: bool = None, rvol_tod: float = None, daily_highs: list = None) -> dict:
    """Pressure -> Confirmation -> Entry -> Stop-loss. Deliberately does NOT
    fire on pressure/volume alone. Entry is only ever evaluated on a
    COMPLETED 5-min candle close -- `payload`'s series are built from
    already-closed historical bars (see compute_chart_payload), never a
    live in-progress candle, so a price that briefly wicks through
    resistance and fails back below it never reads as a breakout here; only
    a bar that actually *closed* above it does.

    Checks (each contributes one, deliberately non-redundant, vote):
      1. Short-term trend   -- price above VWAP AND EMA12>EMA26 agree
         (merged into one vote: these two mostly measure the same "is
         recent price action bullish" thing, so counting them separately
         would double-count that evidence)
      2. Immediate momentum -- higher-high/higher-low over the last ~20 min
         (4 bars). Weak evidence alone -- this is a momentum read, not proof
         of a sustained trend.
      3. 15-min structure   -- same higher-high/higher-low check on bars
         bucketed into ~15-min blocks -- a slower, sturdier structure read
         than #2.
      4. Relative volume    -- vs the SAME time-of-day slot over the prior
         ~20 sessions if `rvol_tod` is supplied (see compute_time_of_day_rvol
         -- accounts for e.g. 9:15-9:20 always trading heavier than
         11:00-11:05), else falls back to the blunter volume-vs-20-bar-average.
      5. Resistance close   -- a real CLOSE above resistance, not a wick.
      6. Strong candle body -- bullish, body >=50% of the bar's range.
      7. ADX + DI           -- ADX alone has no direction; only ADX>=20 WITH
         +DI>-DI counts as real trending strength behind the move.
      8. Reward:risk to the next daily resistance >= 1.5 -- only checked if
         `daily_highs` is supplied (a list of recent daily high prices, e.g.
         the last ~120 sessions); finds the nearest daily swing high ABOVE
         this breakout's own resistance level and requires the room up to
         it to be at least 1.5x the stop distance. Buying a breakout that
         sits directly under another overhead resistance level is a poor
         risk/reward trade even if every other check passes. Skipped
         entirely (doesn't count toward total/passed) when `daily_highs`
         isn't supplied, or when there's no daily high on record above the
         current resistance (nothing overhead within the lookback -- treated
         as room enough, not a fail).

    `daily_trend_bullish` (see _daily_trend_bullish) doesn't count toward
    the vote above -- it decides WHICH verdict a full pass earns. A
    trend-following breakout (daily trend intact) earns STRONG BUY; a
    counter-trend breakout earns the same full pass PLUS very-strong
    volume (RVOL>=2.0) and a VWAP reclaim to be called REVERSAL BUY
    instead -- treated as a different, higher-risk strategy, and never
    auto-included in the Confirmed Breakouts list or Portfolio Builder
    (see score_universe_breakouts).

    Symmetric bearish/breakdown case is not implemented -- long-only,
    matching the worked example given.

    Backtested (see backtest/intraday_backtest.py, re-run weekly via cron on
    the FULL NSE universe -- results at /backtest/intraday, segmented by
    `signal_version` since the check set has changed). A first small-sample
    run (70 trades, only the 40 most liquid names, 2026-08-16) looked
    gross-positive (+0.017R/trade) -- but that was partly an artifact of
    testing only the cleanest-trading, most liquid names. Re-run against the
    full universe (~1,700 stocks after the price-band filter, 210 trades,
    same day): 42.9% win rate, profit factor 0.97, expectancy -0.015R/trade
    GROSS, and -0.163R/trade net of realistic costs (0.15% round-trip).
    This is NOT a validated system -- at true market scale the edge is
    negative even before costs. Zero REVERSAL BUY signals fired (the
    very-strong-RVOL bar it requires is rare), so that verdict remains
    unvalidated. Structural finding that held at scale: ~43% of trades never
    hit target or stop and were forced to exit at end-of-day -- the
    1.5x-risk target is often too far for a single session. Check #8 (min
    reward:risk) was added specifically to address this; its own isolated
    effect has NOT been cleanly measured yet since the "v2-min-rr" trades in
    this run came from a different, broader stock population than
    "v1-7check", not a controlled re-run of the same names -- don't credit
    or blame check #8 for the score difference between the two versions
    yet. None of the numeric thresholds (RVOL bands, ADX>=20, ATR
    multipliers, the 1.5:1 reward:risk minimum, the 1.5x target) have been
    individually tuned against backtest data -- deliberately not; the honest
    next step is proving or disproving the edge at this scale, not adding
    more parameters to tune."""
    close = _last_valid(payload["close"])
    open_ = _last_valid(payload["open"])
    high = _last_valid(payload["high"])
    low = _last_valid(payload["low"])
    vwap_last = _last_valid(payload["vwap"])
    volume = _last_valid(payload["volume"])
    volume_sma20 = _last_valid(payload["volume_sma20"])
    ema12 = _last_valid(payload["ema12"])
    ema26 = _last_valid(payload["ema26"])
    adx_last = _last_valid(payload["adx14"])
    plus_di = _last_valid(payload["plus_di"])
    minus_di = _last_valid(payload["minus_di"])
    atr_last = _last_valid(payload["atr14"])

    if None in (close, open_, high, low):
        return None

    closes = [v for v in payload["close"] if v is not None]
    highs = [v for v in payload["high"] if v is not None]
    lows = [v for v in payload["low"] if v is not None]

    # Resistance = highest high over the lookback window, EXCLUDING the
    # current (breakout) bar -- otherwise the current bar's own high could
    # define its own resistance and "break" it trivially.
    resistance = max(highs[:-1][-lookback:]) if len(highs) > 1 else None

    # Prospective risk -- computed here (not just at the entry/target/stop
    # block below) so check #8 can evaluate reward:risk against it too.
    # Same structural-stop + ATR-floor formula used for the final stop.
    prospective_risk = None
    if resistance is not None:
        structural_low = min(lows[-4:]) if len(lows) >= 4 else low
        structural_stop_prospective = min(resistance, structural_low) * 0.998
        structural_risk_prospective = close - structural_stop_prospective
        atr_floor_risk_prospective = 0.75 * atr_last if atr_last else 0
        prospective_risk = max(structural_risk_prospective, atr_floor_risk_prospective)

    checks = []

    # 1. Short-term trend -- VWAP + EMA12/26 merged into a single vote (see
    # docstring: they're correlated evidence, not two independent signals).
    vwap_side = (close > vwap_last) if vwap_last is not None else None
    ema_side = (ema12 > ema26) if (ema12 is not None and ema26 is not None) else None
    trend_short_ok = vwap_side is True and ema_side is True
    if vwap_side is None and ema_side is None:
        trend_short_text = "VWAP/EMA data not available."
    else:
        trend_short_text = (
            f"Price is above VWAP (₹{vwap_last:.2f}) and short-term EMA trend (12/26) agrees." if trend_short_ok else
            "Price/VWAP and EMA12/26 don't both agree on a bullish short-term trend."
        )
    checks.append({"pass": trend_short_ok, "text": trend_short_text})

    # 2. Immediate momentum -- 5-min HH/HL, ~20 min. Weak on its own.
    momentum_5m_ok = False
    if len(highs) >= 4 and len(lows) >= 4:
        recent_high, recent_low = max(highs[-2:]), min(lows[-2:])
        prior_high, prior_low = max(highs[-4:-2]), min(lows[-4:-2])
        momentum_5m_ok = recent_high > prior_high and recent_low > prior_low
    checks.append({"pass": momentum_5m_ok, "text": (
        "Immediate momentum (last ~20 min): higher highs and higher lows." if momentum_5m_ok else
        "Immediate momentum (last ~20 min): no clear higher-high/higher-low yet."
    )})

    # 3. 15-min structure -- sturdier version of #2, bucketed into ~15-min blocks.
    bucket_highs, bucket_lows = _bucket_extremes(highs, lows, bucket_size=3)
    structure_15m_ok = False
    if len(bucket_highs) >= 4:
        recent_h, recent_l = max(bucket_highs[-2:]), min(bucket_lows[-2:])
        prior_h, prior_l = max(bucket_highs[-4:-2]), min(bucket_lows[-4:-2])
        structure_15m_ok = recent_h > prior_h and recent_l > prior_l
    checks.append({"pass": structure_15m_ok, "text": (
        "15-min structure: higher highs and higher lows -- an actual intraday trend, not just a momentum blip." if structure_15m_ok else
        "15-min structure: not yet showing a genuine higher-high/higher-low intraday trend."
    )})

    # 4. Relative volume -- time-of-day RVOL if supplied, else the blunter fallback.
    using_tod_rvol = rvol_tod is not None
    vol_ratio = rvol_tod if using_tod_rvol else ((volume / volume_sma20) if (volume is not None and volume_sma20) else None)
    vol_ok = vol_ratio is not None and vol_ratio >= 1.5  # "strong" band
    if vol_ratio is not None:
        kind = "vs the same time-of-day slot" if using_tod_rvol else "vs its recent average (blunt fallback -- no time-of-day baseline available)"
        vol_text = f"Relative volume is {vol_ratio:.1f}x ({rvol_label(vol_ratio)}) {kind}."
    else:
        vol_text = "Volume data unavailable."
    checks.append({"pass": vol_ok, "text": vol_text})

    # 5. Resistance close (not a wick).
    breakout_ok = resistance is not None and close > resistance
    checks.append({"pass": breakout_ok, "text": (
        f"Price closed at ₹{close:.2f}, above resistance (₹{resistance:.2f}) — a real close, not just a wick touching it." if breakout_ok and resistance is not None else
        f"Price (₹{close:.2f}) hasn't closed above resistance (₹{resistance:.2f}) yet." if resistance is not None else
        "Not enough history yet to establish a resistance level."
    )})

    # 6. Strong bullish candle body.
    candle_range = high - low
    body_ratio = ((close - open_) / candle_range) if candle_range > 0 else 0
    strong_body_ok = close > open_ and body_ratio >= 0.5
    checks.append({"pass": strong_body_ok, "text": f"Breakout candle has a strong bullish body ({body_ratio*100:.0f}% of its range)." if strong_body_ok else "Candle body is weak/indecisive — could be a wick-driven fake-out."})

    # 7. ADX + DI -- ADX has no direction on its own; only meaningful paired with +DI/-DI.
    adx_ok = adx_last is not None and adx_last >= 20 and plus_di is not None and minus_di is not None and plus_di > minus_di
    if adx_last is not None:
        adx_text = f"ADX {adx_last:.0f} with +DI {'>' if (plus_di or 0) > (minus_di or 0) else '<='} -DI -- {'real trending strength behind this.' if adx_ok else 'not a confirmed uptrend by strength+direction together.'}"
    else:
        adx_text = "ADX/DI data not available."
    checks.append({"pass": adx_ok, "text": adx_text})

    # 8. Reward:risk to the next daily resistance -- only if daily_highs was
    # supplied. Finds the nearest daily swing high strictly above this
    # breakout's own resistance level; buying right underneath another
    # overhead level is a poor trade even with every other check passing.
    if daily_highs and resistance is not None and prospective_risk and prospective_risk > 0:
        overhead_candidates = [h for h in daily_highs if h > resistance * 1.001]
        next_resistance = min(overhead_candidates) if overhead_candidates else None
        if next_resistance is not None:
            reward = next_resistance - close
            rr_ratio = reward / prospective_risk
            rr_ok = rr_ratio >= 1.5
            checks.append({"pass": rr_ok, "text": (
                f"Room to the next daily resistance (₹{next_resistance:.2f}) gives a {rr_ratio:.1f}:1 reward:risk -- {'enough room to be worth the risk.' if rr_ok else 'not enough room before hitting another overhead level.'}"
            )})
        # else: no daily high on record above this resistance within the
        # supplied window -- nothing known to be overhead, so this check is
        # skipped rather than assumed to fail.

    if daily_trend_bullish is not None:
        checks.append({"pass": daily_trend_bullish, "text": (
            "Daily chart isn't in a downtrend (above its 50-day average, no sharp decline over the last 10 sessions)." if daily_trend_bullish else
            "⚠ Daily chart is in a DOWNTREND (below its 50-day average and/or down sharply over the last 10 sessions)."
        )})

    # The "don't chase the first spike" trap: prior bar spiked up hard, and
    # THIS bar is already reversing -- that prior spike was likely absorption
    # or profit-booking, not a real move to buy into.
    spike_reversal = False
    if len(closes) >= 3:
        prior_move = (closes[-2] - closes[-3]) / closes[-3] if closes[-3] else 0
        current_move = (closes[-1] - closes[-2]) / closes[-2] if closes[-2] else 0
        spike_reversal = prior_move > 0.003 and current_move < -0.001

    # Expanded anti-chase: price already stretched a long way from VWAP
    # relative to its own normal volatility (ATR) -- even without an
    # outright reversal yet, chasing an already-extended move has poor
    # risk/reward. Require a pullback instead.
    overextended = False
    if vwap_last and atr_last and atr_last > 0:
        overextended = (close - vwap_last) / atr_last > 2.5

    passed = sum(1 for c in checks if c["pass"])
    total = len(checks)
    counter_trend = daily_trend_bullish is False
    full_pass = passed == total

    if spike_reversal:
        verdict, css = "DON'T CHASE", "bad"
        headline = "Price spiked hard on the prior bar and is already reversing — classic absorption/profit-booking, not a genuine breakout. Wait for a fresh setup."
    elif overextended:
        verdict, css = "TOO EXTENDED", "caution"
        headline = f"Price is already {(close - vwap_last) / atr_last:.1f}x ATR above VWAP — stretched too far to chase safely. Wait for a pullback toward VWAP before entering."
    elif counter_trend and full_pass and vol_ratio is not None and vol_ratio >= 2.0:
        # Reversal breakout: the daily trend is down, but this clears a much
        # higher evidence bar than a trend-following breakout needs -- every
        # confirmation plus very-strong (>=2x) volume. Still a different,
        # higher-risk strategy than STRONG BUY -- see score_universe_breakouts.
        verdict, css = "REVERSAL BUY (high risk)", "caution"
        headline = ("Daily trend is still bearish, but this clears every confirmation PLUS very-strong volume — a "
                    "genuine reversal candidate, not just a bounce. Still counter-trend and unproven: treat as a "
                    "different, higher-risk strategy than a trend-following breakout, size accordingly.")
    elif counter_trend and breakout_ok:
        verdict, css = "COUNTER-TREND BOUNCE", "bad"
        headline = ("This breaks a short-term resistance level, but the DAILY chart is still in a downtrend and the "
                    "evidence isn't strong enough to call it a reversal (needs every confirmation plus RVOL>=2.0). "
                    "Likely a bounce inside a larger downtrend, not a genuine breakout.")
    elif full_pass:
        verdict, css = "STRONG BUY", "good"
        headline = f"All {total} confirmations line up with an intact daily trend — a genuine, confirmed breakout."
    elif breakout_ok and vol_ok and not (momentum_5m_ok or structure_15m_ok):
        verdict, css = "CAUTION", "caution"
        headline = "Price and volume broke resistance, but without a clean up-swing behind it yet — could still be absorption. Wait one more bar."
    elif vol_ok and not breakout_ok:
        verdict, css = "WATCHING", "caution"
        headline = "Volume is picking up near resistance but price hasn't confirmed a close above it — this is the pressure stage, not the buy signal yet."
    else:
        verdict, css = "NO SETUP", "bad"
        headline = f"Only {passed}/{total} confirmations — not enough evidence for a real breakout right now."

    entry = target = stop = None
    if verdict in ("STRONG BUY", "REVERSAL BUY (high risk)") and prospective_risk and prospective_risk > 0:
        entry = close
        risk = prospective_risk
        stop = entry - risk
        target = entry + 1.5 * risk

    return {
        "verdict": verdict,
        "css": css,
        "headline": headline,
        "checks": checks,
        "passed": passed,
        "total": total,
        "resistance": resistance,
        "signal_version": BREAKOUT_SIGNAL_VERSION,
        "entry": entry,
        "target": target,
        "stop": stop,
    }


RETEST_SIGNAL_VERSION = "v1-retest"


def breakout_retest_signal(payload: dict, lookback: int = 20, retest_window: int = 10, daily_trend_bullish: bool = None, rvol_tod: float = None) -> dict:
    """A second, SEPARATE entry pattern alongside breakout_confirmation_signal:
    instead of buying the bar that first closes above resistance (which can
    mean chasing a bar that's already run), this looks for a pullback BACK
    to that same level (now acting as support) that holds, then a bullish
    reversal candle off it -- often a tighter stop and better reward:risk
    than buying the initial breakout bar, at the cost of missing moves that
    never pull back.

    NOT YET BACKTESTED. This is a new pattern added directly from review
    feedback, not something with a measured track record like
    breakout_confirmation_signal -- do not assume it works just because the
    logic sounds reasonable; that is exactly the mistake this whole app's
    backtesting effort exists to avoid. Treat any RETEST BUY verdict as
    experimental until it has its own walk-forward backtest results.

    Pattern, most-recent-bar-first:
      1. Somewhere in the last `retest_window` bars (excluding the current
         one), a bar closed above the resistance level (highest high over
         `lookback` bars before THAT bar) -- the original breakout.
      2. After that breakout bar, at least one bar pulled back toward the
         breakout level (low came within 1x ATR of it) without closing
         back below it by more than a small margin (allows a wick-through,
         not a real breakdown).
      3. The CURRENT bar is a bullish reversal off that support: closes
         higher than it opens, with a real body, and back above the
         breakout level -- the retest held and the move is resuming.
      4. Same supporting confirmations as the breakout signal: price above
         VWAP, EMA12>EMA26, real relative volume, ADX+DI trend strength.

    Entry/stop/target: entry at the current close; stop just under the
    retest low (tighter than breakout_confirmation_signal's stop by
    construction, since the retest low is closer to entry than the
    original breakout bar's low); target at 1.5x that risk, same
    convention as the primary signal."""
    close = _last_valid(payload["close"])
    open_ = _last_valid(payload["open"])
    vwap_last = _last_valid(payload["vwap"])
    volume = _last_valid(payload["volume"])
    volume_sma20 = _last_valid(payload["volume_sma20"])
    ema12 = _last_valid(payload["ema12"])
    ema26 = _last_valid(payload["ema26"])
    adx_last = _last_valid(payload["adx14"])
    plus_di = _last_valid(payload["plus_di"])
    minus_di = _last_valid(payload["minus_di"])
    atr_last = _last_valid(payload["atr14"])

    highs = [v for v in payload["high"] if v is not None]
    lows = [v for v in payload["low"] if v is not None]
    closes = [v for v in payload["close"] if v is not None]
    opens = [v for v in payload["open"] if v is not None]

    if close is None or open_ is None or len(highs) < lookback + retest_window + 2 or not atr_last:
        return None

    n = len(highs)
    # Search backward through the retest window for a genuine breakout bar
    # followed by a held pullback -- most recent qualifying pattern wins.
    breakout_idx = None
    for j in range(n - 2, n - 1 - retest_window, -1):
        if j - lookback < 0:
            break
        level = max(highs[j - lookback:j])
        if closes[j] > level:
            breakout_idx = j
            breakout_level = level
            break

    if breakout_idx is None or breakout_idx >= n - 1:
        return None  # no breakout in the window, or it was the current bar itself (that's the OTHER signal's job)

    pullback_bars = list(range(breakout_idx + 1, n - 1))
    retest_held = False
    retest_low = None
    if pullback_bars:
        pb_lows = [lows[k] for k in pullback_bars]
        pb_closes = [closes[k] for k in pullback_bars]
        retest_low = min(pb_lows)
        came_close_enough = (retest_low - breakout_level) <= atr_last  # touched back near the level
        no_real_breakdown = min(pb_closes) > breakout_level * 0.995  # allow a small wick-equivalent close, not a real breakdown
        retest_held = came_close_enough and no_real_breakdown

    checks = []
    checks.append({"pass": breakout_idx is not None, "text": f"Broke above ₹{breakout_level:.2f} {n - 1 - breakout_idx} bars ago." if breakout_idx is not None else "No recent breakout found."})
    checks.append({"pass": retest_held, "text": (
        f"Pulled back to ₹{retest_low:.2f}, held above the breakout level without a real breakdown." if retest_held else
        "Pullback either didn't come back to test the level, or broke back down through it."
    )})

    strong_reversal_body = False
    candle_range = highs[-1] - lows[-1]
    if candle_range > 0:
        body_ratio = (close - open_) / candle_range
        strong_reversal_body = close > open_ and body_ratio >= 0.4
    checks.append({"pass": strong_reversal_body, "text": "Current candle is a real bullish reversal off support." if strong_reversal_body else "Current candle isn't a convincing bullish reversal yet."})

    vwap_side = (close > vwap_last) if vwap_last is not None else None
    ema_side = (ema12 > ema26) if (ema12 is not None and ema26 is not None) else None
    trend_ok = vwap_side is True and ema_side is True
    checks.append({"pass": trend_ok, "text": "Price above VWAP and EMA12>EMA26 agree." if trend_ok else "VWAP/EMA trend not confirming."})

    using_tod_rvol = rvol_tod is not None
    vol_ratio = rvol_tod if using_tod_rvol else ((volume / volume_sma20) if (volume is not None and volume_sma20) else None)
    vol_ok = vol_ratio is not None and vol_ratio >= 1.2  # lower bar than the breakout signal -- a retest doesn't need a volume spike, just real participation
    checks.append({"pass": vol_ok, "text": f"Relative volume {vol_ratio:.1f}x ({rvol_label(vol_ratio)})." if vol_ratio is not None else "Volume data unavailable."})

    adx_ok = adx_last is not None and adx_last >= 18 and plus_di is not None and minus_di is not None and plus_di > minus_di
    checks.append({"pass": adx_ok, "text": f"ADX {adx_last:.0f}, +DI {'>' if (plus_di or 0) > (minus_di or 0) else '<='} -DI." if adx_last is not None else "ADX/DI unavailable."})

    if daily_trend_bullish is not None:
        checks.append({"pass": daily_trend_bullish, "text": "Daily trend intact." if daily_trend_bullish else "⚠ Daily trend is down."})

    passed = sum(1 for c in checks if c["pass"])
    total = len(checks)
    full_pass = passed == total
    counter_trend = daily_trend_bullish is False

    entry = target = stop = None
    if full_pass and not counter_trend:
        verdict, css = "RETEST BUY", "good"
        headline = f"Broke ₹{breakout_level:.2f}, pulled back and held, now reversing higher — {passed}/{total} confirmations. Experimental setup, not yet backtested."
        entry = close
        structural_stop = (retest_low if retest_low is not None else breakout_level) * 0.998
        risk = max(entry - structural_stop, 0.5 * atr_last)
        stop = entry - risk
        target = entry + 1.5 * risk
    elif counter_trend and full_pass:
        verdict, css = "RETEST (counter-trend)", "bad"
        headline = "Retest pattern confirms, but the daily chart is in a downtrend -- rejected, same rule as the primary breakout signal."
    else:
        verdict, css = "NO RETEST SETUP", "bad"
        headline = f"Only {passed}/{total} confirmations for a breakout-retest -- not enough evidence yet."

    return {
        "verdict": verdict,
        "css": css,
        "headline": headline,
        "checks": checks,
        "passed": passed,
        "total": total,
        "breakout_level": breakout_level,
        "signal_version": RETEST_SIGNAL_VERSION,
        "entry": entry,
        "target": target,
        "stop": stop,
    }


RANGE_SIGNAL_VERSION = "v1-range"


def _hottest_time_slot(multi_day_df: pd.DataFrame, lookback_days: int = 20):
    """Which 5-min time-of-day slot has historically had the largest
    average bar range ((high-low)/close) for this stock, over the
    preceding `lookback_days` sessions -- "when it typically swings most,
    if it swings at all." Used by swing_day_assessment; reuses the SAME
    multi-day intraday fetch already pulled for range_trading_signal, no
    extra cost. Returns None if there's no prior-day history."""
    if multi_day_df is None or multi_day_df.empty or not {"high", "low", "close"}.issubset(multi_day_df.columns):
        return None
    idx = multi_day_df.index
    dates = idx.normalize()
    today = dates.max()
    times = idx.strftime("%H:%M")
    bar_range_pct = (multi_day_df["high"] - multi_day_df["low"]) / multi_day_df["close"] * 100

    tmp = pd.DataFrame({"range_pct": bar_range_pct.to_numpy(), "date": dates, "time": times}, index=idx)
    prior = tmp[tmp["date"] < today]
    if prior.empty:
        return None
    recent_dates = sorted(prior["date"].unique())[-lookback_days:]
    prior = prior[prior["date"].isin(recent_dates)]
    by_slot = prior.groupby("time")["range_pct"].mean()
    if by_slot.empty:
        return None
    return {"hottest_time_slot": by_slot.idxmax(), "hottest_time_slot_avg_range_pct": round(float(by_slot.max()), 3)}


MAX_STALE_DAYS = 4  # a normal Fri->Mon weekend gap is 3 calendar days; anything wider means a genuine missing bar, not just a weekend


def _last_completed_daily_df(daily_df: pd.DataFrame, today=None) -> pd.DataFrame:
    """Strips a trailing bar whose date == `today` -- the data source's
    "latest" daily bar can already be TODAY's own still-forming session
    (confirmed in practice: yfinance keeps updating today's row live
    during market hours, with a fraction of a normal day's volume). A
    partial day's high-low is mechanically smaller than a completed day's
    (less time has elapsed for price to move), so using it as-is anywhere
    "yesterday's close/range" is assumed -- lag1/EWMA volatility, or a
    'prior close' reference price -- systematically UNDERSTATES today's
    real volatility and silently mislabels today's own live/partial price
    as a fixed prior-day reference. Only strips when `today` is explicitly
    given and matches the last row's date -- exactly identifies this case
    without guessing at a system clock, and leaves callers that don't pass
    `today` unaffected.

    ALSO returns None (not just the stripped frame) if the remaining last
    bar is stale by more than MAX_STALE_DAYS -- confirmed in practice
    (FEDERALBNK): yfinance can have a genuine MISSING bar for a single
    stock even on an ordinary trading day (not a market holiday -- other
    stocks had that day's data fine), which would otherwise silently
    anchor "prior close" on data that's actually two or more days old.
    Better to refuse a prediction than anchor on stale-and-silent data."""
    if daily_df is None or daily_df.empty or today is None:
        return daily_df
    if pd.Timestamp(daily_df.index[-1]).date() == pd.Timestamp(today).date():
        daily_df = daily_df.iloc[:-1]
    if daily_df.empty:
        return daily_df
    gap_days = (pd.Timestamp(today).normalize() - pd.Timestamp(daily_df.index[-1]).normalize()).days
    if gap_days > MAX_STALE_DAYS:
        return None
    return daily_df


_PREDICTION_CALIBRATION = None  # lazy-loaded cache, see _load_prediction_calibration


def _load_prediction_calibration() -> dict:
    """Lazy-loads backtest/prediction_interval_calibration.csv (see
    backtest.swing_day_backtest._build_calibration): for each stock, how
    often (out-of-sample) its own backtested swing estimate
    (live_expected_range_pct -- the same EWMA/lag-1/trailing-month/lag-2
    blend computed live below) landed within a reasonable tolerance of
    what actually happened. This is a DIAGNOSTIC only -- it does NOT
    rescale expected_range_pct. An earlier version of this rescaled the
    estimate to chase an order-fill-rate target, which shrank real,
    useful swing estimates (e.g. LT: 1.16% predicted, 1.05% actual --
    already close) down to economically meaningless widths (0.17%, well
    below round-trip transaction costs) chasing an unrelated metric.
    Trust the backtested estimate itself; just report how good it's
    proven to be."""
    global _PREDICTION_CALIBRATION
    if _PREDICTION_CALIBRATION is None:
        path = ROOT / "backtest" / "prediction_interval_calibration.csv"
        if path.exists():
            calib_df = pd.read_csv(path)
            _PREDICTION_CALIBRATION = {"by_symbol": calib_df.set_index("symbol").to_dict("index")}
        else:
            _PREDICTION_CALIBRATION = {"by_symbol": {}}
    return _PREDICTION_CALIBRATION


def swing_day_assessment(daily_df: pd.DataFrame, intraday_multi_day_df: pd.DataFrame = None, today=None, article_count: int = 0, lookback_years: int = 5, recent_days: int = 10, symbol: str = None) -> dict:
    """Checks range_trading_signal's "is today a quiet range day" read
    against the stock's own REAL history, instead of trusting today's
    intraday snapshot alone -- today's ADX/range-width alone can't tell a
    genuinely range-bound stock from one that's just quiet for the moment
    before a real move.

    Combines SEVEN signals into one 0-100 swing_day_score -- higher means
    more likely today is a big-swing day (bad for range trading), lower
    means more likely a genuine quiet/range day (good for range trading).
    Weights are BACKTESTED (see backtest/swing_day_backtest.py), not
    hand-picked -- walk-forward across the FULL NSE universe (every stock
    with >=2 years of daily history, ~1750 stocks, NOT pre-filtered to
    whichever ones already looked range-feasible -- that would bias the fit
    toward an unrepresentative, already-quiet subpopulation), ~7 years of
    daily bars, 2,885,943 no-lookahead samples, fits R²=0.336. Per the
    textbook's (otexts.com/fpppy Ch.5) principle that a forecast has no
    value unless it beats a naive benchmark: the fitted model beats BOTH a
    lag-1-naive forecast (RMSE 2.45 vs 3.04) and a stock's-own-mean-naive
    forecast (RMSE 2.45 vs 2.83), with residual lag-1 autocorrelation of
    -0.0001 (essentially zero -- nothing exploitable left in the
    residuals):
      1. EWMA volatility (41% weight) -- exponentially-weighted (span=10,
         grid-searched against spans 3/5/10/15/20/30, 10 won) moving
         average of daily range%, a recency-weighted volatility estimate.
         Correlation with next-day realized range%: 0.566 -- by FAR the
         single strongest factor, and even more dominant on this broader,
         unbiased population than on the earlier narrow one.
      2. Yesterday's own range%, lag-1 (19% weight) -- correlation 0.491.
      3. Trailing 21-day (prior month) raw average range% (8% weight) --
         correlation 0.510, real incremental signal beyond EWMA/lag-1.
      4. Recent-volatility PERCENTILE RANK (7% weight) -- where the last 10
         days' average range% sits in this stock's own full-history
         distribution. Correlation 0.285 -- on the earlier, narrower
         46-stock population this looked negligible (0.147) and was
         dropped; on the full, representative universe it carries real
         independent signal after all (the earlier population's own
         low-volatility skew was suppressing it).
      5. Lag-2 (2 days ago's range%, 3% weight) -- correlation 0.414, still
         real signal beyond lag-1, though far weaker than on the narrower
         population. Lag-3 (0.6%) and lag-5 (0.1%) were tested and dropped
         here -- on this broader, more representative population the ACF
         sweep past lag-2 adds essentially nothing once EWMA/lag-1/lag-2
         already account for the real autocorrelation.
      6. Day-of-week seasonality (3% weight) -- correlation 0.015.
      7. Today's news volume (20% weight) -- UNBACKTESTED: this app's news
         history (RSS/GDELT) doesn't reach back the ~5 years the backtest
         needs (see README's Known Limitations). Kept at its original,
         hand-picked, illustrative weight.
    Month seasonality was tested and dropped (0.0% of the fitted weight).

    Also reports, for actually sizing a trade around:
      - expected_range_pct: this stock's own backtested typical-swing
        estimate (the EWMA/lag-1/trailing-month/lag-2 blend above), used
        DIRECTLY to build expected_low/expected_high -- no rescaling. An
        earlier version of this distorted the width to hit an order-fill-
        rate target, which shrank real, useful estimates down to
        economically meaningless bands (well below round-trip transaction
        costs) chasing the wrong thing. By explicit request: trust the
        backtested "how much does this stock usually swing" number,
        centered on yesterday's close.
      - prediction_accuracy_pct: a pure DIAGNOSTIC -- how often, out-of-
        sample, this exact stock's swing estimate has landed within a
        reasonable tolerance (0.5x-1.5x) of the realized range% that
        actually happened (or None if too little history to have proven
        one yet) -- callers use this to only surface stocks where the
        estimate has genuinely proven itself reliable, not just any
        estimate.
      - range_trading_confidence_pct: 100 - swing_day_score, i.e. how much
        the stock's own history supports treating today as a genuine range
        day worth trading as one.
      - hottest_time_slot (if intraday_multi_day_df supplied): the 5-min
        time-of-day slot with the largest historical average range for
        this stock, over the last 20 sessions (NOT covered by the backtest
        above -- a separate, still-unvalidated read).
      - trend_1mo_pct: plain price change over the last ~21 trading days --
        feasibility/confidence are purely about range-WIDTH, not direction,
        so a "usually ranges" stock can still be grinding steadily lower;
        this is what callers use to filter those out (see
        score_universe_range_trading).

    Returns None if there isn't enough daily history (needs >= 60 valid
    daily bars)."""
    if daily_df is None or daily_df.empty or not {"high", "low", "close"}.issubset(daily_df.columns):
        return None
    daily_df = _last_completed_daily_df(daily_df, today)
    if daily_df is None or daily_df.empty:
        return None
    df = daily_df.tail(252 * lookback_years)
    range_pct = ((df["high"] - df["low"]) / df["close"] * 100).dropna()
    if len(range_pct) < 60:
        return None

    overall_avg_range_pct = float(range_pct.mean())
    if overall_avg_range_pct <= 0:
        return None
    if len(range_pct) < max(3, recent_days // 2) + 1:
        return None

    # EWMA (span=recent_days, backtest-confirmed optimal -- see docstring)
    # and yesterday's own range% (lag-1) -- the two backtest-dominant
    # factors. Both computed on data through the LAST available bar, which
    # is now GUARANTEED to be a completed prior day, not today's own
    # still-forming one (see _last_completed_daily_df above); no shift
    # needed here the way the backtest needed one, since this isn't
    # walking forward through history, it's a single live call anchored
    # on "now."
    ewma_range_pct = float(range_pct.ewm(span=recent_days, adjust=False).mean().iloc[-1])
    lag1_range_pct = float(range_pct.iloc[-1])
    # ACF sweep (otexts.com/fpppy Ch.4/9) -- how far back does
    # autocorrelation actually extend, not just yesterday. Falls back to
    # lag-1 itself if there isn't enough history yet for the deeper lag
    # (only matters right at the 60-bar minimum-history floor above).
    # lag-3/5 were tested (see docstring) and found negligible on the full
    # universe -- not computed here, only lag-2 survived.
    lag2_range_pct = float(range_pct.iloc[-2]) if len(range_pct) >= 2 else lag1_range_pct
    trailing_21d_avg_range_pct = float(range_pct.tail(21).mean())
    # Percentile rank of the recent (last recent_days) average range% in
    # this stock's own full-history distribution -- 0-100, already on a
    # comparable scale to the other 0-100 scores below (50 = recent
    # volatility sits at the median of this stock's own history).
    recent_avg_range_pct = float(range_pct.tail(recent_days).mean())
    recent_percentile_score = float((range_pct <= recent_avg_range_pct).mean() * 100)

    now_date = pd.Timestamp(today) if today is not None else pd.Timestamp(df.index[-1])
    this_weekday = now_date.dayofweek
    weekday_of_idx = range_pct.index.dayofweek
    weekday_mask = weekday_of_idx == this_weekday
    weekday_avg_range_pct = float(range_pct[weekday_mask].mean()) if weekday_mask.sum() >= 10 else overall_avg_range_pct
    weekday_ratio = weekday_avg_range_pct / overall_avg_range_pct
    weekday_score = float(np.clip((weekday_ratio - 1.0) * 100 + 50, 0, 100))

    def _score(value):
        return float(np.clip((value / overall_avg_range_pct - 1.0) * 100 + 50, 0, 100))

    ewma_score = _score(ewma_range_pct)
    lag1_score = _score(lag1_range_pct)
    lag2_score = _score(lag2_range_pct)
    trailing_21d_score = _score(trailing_21d_avg_range_pct)

    # No news at all reads as a mild BELOW-neutral baseline (quieter than
    # "unknown"), scaling up to 100 once article_count reaches 3+ for a day
    # -- illustrative threshold, not fitted to any actual news-volume/range
    # relationship (this app's news coverage itself is too thin -- RSS/GDELT,
    # not full market coverage -- to fit that honestly).
    news_score = float(np.clip(article_count / 3.0 * 100, 0, 100)) if article_count else 30.0

    # Weights below are BACKTESTED (backtest/swing_day_backtest.py,
    # 2,885,943 no-lookahead samples across the FULL NSE universe) -- the
    # price-history 80% is split across these 6 factors in proportion to
    # their fitted joint OLS weights (see docstring); news stays
    # unbacktested at its original hand-picked 20%.
    swing_day_score = round(
        0.4093 * ewma_score + 0.1902 * lag1_score + 0.0814 * trailing_21d_score
        + 0.0661 * recent_percentile_score + 0.0266 * lag2_score + 0.0266 * weekday_score
        + 0.20 * news_score, 1,
    )
    range_trading_confidence_pct = round(100 - swing_day_score, 1)

    # Point estimate of today's actual range%, blended from the four
    # magnitude-comparable (raw range%, not 0-100 score) factors, weighted
    # by their relative fitted importance among just themselves (renormalized
    # to sum to 1 -- weekday_ratio/recent_percentile/news excluded here,
    # they're not range% magnitudes so don't belong in a weighted-average-
    # of-range% blend).
    point_expected_range_pct = round(
        0.5786 * ewma_range_pct + 0.2688 * lag1_range_pct
        + 0.1150 * trailing_21d_avg_range_pct + 0.0376 * lag2_range_pct, 2,
    )

    # expected_range_pct IS the point estimate -- no rescaling. Per
    # explicit request: trust each stock's own backtested swing estimate
    # directly (the average/typical-move read above), rather than
    # distorting its width to chase a different target metric.
    # prediction_accuracy_pct is a pure diagnostic: how often (out-of-
    # sample) this exact stock's estimate has landed within a reasonable
    # tolerance of the actual realized range% (see
    # backtest.swing_day_backtest._build_calibration) -- None if there's
    # not enough history yet to have proven one.
    expected_range_pct = point_expected_range_pct
    calibration = _load_prediction_calibration()
    calib_row = calibration["by_symbol"].get(symbol) if symbol else None
    prediction_accuracy_pct = None
    if calib_row:
        raw_accuracy = calib_row.get("accuracy_pct")
        if raw_accuracy is not None and not pd.isna(raw_accuracy):
            prediction_accuracy_pct = round(float(raw_accuracy), 1)

    # How feasible range trading structurally is for THIS stock: % of the
    # last lookback_years' days that were a genuine range day (< 3% daily
    # range), a FIXED cross-stock threshold (not self-referential), so it
    # actually discriminates "usually ranges" from "usually swings" --
    # see backtest/swing_day_backtest.py's _range_day_frequency.
    range_day_frequency_pct = round(float((range_pct < 3.0).mean() * 100), 1)

    # Feasibility/confidence above are PURELY about volatility/range-width
    # -- they say nothing about which way the stock has actually been
    # going. A stock can post a tiny daily range every single day while
    # still grinding steadily lower over weeks; "range-bound" is not the
    # same claim as "not falling." trend_1mo_pct is the plain price change
    # over the last ~21 trading days (~1 calendar month), used by callers
    # as a real structural filter, not just a display number.
    closes = df["close"].dropna()
    trend_1mo_pct = round(float((closes.iloc[-1] / closes.iloc[-22] - 1) * 100), 2) if len(closes) >= 22 else None

    if swing_day_score >= 65:
        label = "Elevated swing risk"
    elif swing_day_score <= 35:
        label = "Reinforces a quiet/range read"
    else:
        label = "Typical volatility for this stock"

    result = {
        "ewma_range_pct": round(ewma_range_pct, 2),
        "lag1_range_pct": round(lag1_range_pct, 2),
        "overall_avg_range_pct": round(overall_avg_range_pct, 2),
        "expected_range_pct": expected_range_pct,
        "prediction_accuracy_pct": prediction_accuracy_pct,
        "weekday_ratio": round(weekday_ratio, 2),
        "range_day_frequency_pct": range_day_frequency_pct,
        "trend_1mo_pct": trend_1mo_pct,
        "article_count": article_count,
        "swing_day_score": swing_day_score,
        "range_trading_confidence_pct": range_trading_confidence_pct,
        "label": label,
        "years_of_history": round(len(df) / 252, 1),
    }
    hottest = _hottest_time_slot(intraday_multi_day_df) if intraday_multi_day_df is not None else None
    if hottest:
        result.update(hottest)
    return result


def range_trading_signal(payload: dict, lookback_bars: int = 40, adx_max: float = 20.0, max_range_width_pct: float = 3.0, near_zone_pct: float = 25.0) -> dict:
    """A THIRD intraday pattern, distinct from breakout_confirmation_signal
    and breakout_retest_signal: instead of trading a level BREAKING, this
    looks for a stock that's STAYING inside a well-defined, tight intraday
    range on a genuinely quiet/sideways day (low ADX = no real trend), and
    flags when price is near the bottom of that range (a potential buy,
    with a tight stop just below the range) versus near the top (a
    potential sell/short zone -- explicitly NOT a buy signal here) versus
    stuck in the middle (no edge either way). This is the classic
    range-trading playbook: buy near support, sell near resistance, tight
    stops just beyond the range -- a genuinely different strategy from
    "buy the breakout," not a variant of it. EXPERIMENTAL, NOT backtested.

    Range is today's high/low over the last `lookback_bars` 5-min bars (not
    necessarily the whole session) -- a stock that ranged tightly all
    morning and broke out in the afternoon should read off its RECENT bars,
    not get penalized for a move hours ago. Requires ADX < adx_max (no real
    trend by strength) AND the range itself to be tight
    (<=max_range_width_pct wide) -- a wide swinging day is chop, not a
    range, and doesn't carry the same tight-stop risk/reward this pattern
    depends on.

    Returns None if there isn't enough bar history. Returns {"verdict",
    "checks", "range_high", "range_low", "range_width_pct",
    "position_in_range_pct": 0 (at the low) to 100 (at the high), "entry",
    "target", "stop" (all None unless verdict is "BUY near support"),
    "close", "signal_version"}."""
    highs = [v for v in payload["high"][-lookback_bars:] if v is not None]
    lows = [v for v in payload["low"][-lookback_bars:] if v is not None]
    if len(highs) < 15 or len(lows) < 15:
        return None

    close = _last_valid(payload["close"])
    adx_last = _last_valid(payload["adx14"])
    if close is None:
        return None

    range_high = max(highs)
    range_low = min(lows)
    if range_low <= 0 or range_high <= range_low:
        return None

    range_width_pct = round((range_high - range_low) / range_low * 100, 2)
    position_in_range_pct = round((close - range_low) / (range_high - range_low) * 100, 1)

    checks = []
    is_ranging = adx_last is not None and adx_last < adx_max
    checks.append({
        "pass": is_ranging,
        "text": (f"ADX {adx_last:.0f} -- no strong trend, a genuine quiet/sideways day." if is_ranging
                 else f"ADX {adx_last:.0f} -- real trending strength present, this isn't a range (a breakout play fits better).") if adx_last is not None
        else "ADX unavailable.",
    })

    tight_ok = range_width_pct <= max_range_width_pct
    checks.append({
        "pass": tight_ok,
        "text": f"Range is {range_width_pct}% wide (₹{range_low:.2f}-₹{range_high:.2f}) -- "
                + ("tight enough for a real tight-stop range trade." if tight_ok else "too wide to be a genuine tight range -- this is chop."),
    })

    genuinely_ranging = is_ranging and tight_ok
    near_support = genuinely_ranging and position_in_range_pct <= near_zone_pct
    near_resistance = genuinely_ranging and position_in_range_pct >= (100 - near_zone_pct)

    entry = target = stop = None
    if not genuinely_ranging:
        verdict = "NOT RANGING (skip)"
    elif near_support:
        verdict = "BUY near support"
        entry = close
        stop = round(range_low * 0.997, 2)          # tight stop just below the range
        target = round(range_low + 0.8 * (range_high - range_low), 2)  # short of the top, leaving room before resistance
    elif near_resistance:
        verdict = "SELL/AVOID near resistance"
    else:
        verdict = "MID-RANGE (no edge)"

    return {
        "verdict": verdict,
        "checks": checks,
        "range_high": round(range_high, 2),
        "range_low": round(range_low, 2),
        "range_width_pct": range_width_pct,
        "position_in_range_pct": position_in_range_pct,
        "entry": entry,
        "target": target,
        "stop": stop,
        "close": round(close, 2),
        "signal_version": RANGE_SIGNAL_VERSION,
    }


def _daily_trend_bullish(daily_df):
    """True/False read of the stock's own daily-chart trend, used to veto
    intraday breakouts that are just a bounce against a real decline (see
    breakout_confirmation_signal). Deliberately NOT the classic 200-day SMA
    -- that reacts over ~10 months and would completely miss a sharp move
    like -17% over the PRIOR WEEK if the stock had a longer bullish history
    before that, which is exactly the failure mode this exists to catch.
    Bearish if EITHER: price is below its 50-day average (medium-term trend
    down), OR the last 10 trading days' return is worse than -5% (a
    fast-reacting check that catches a sharp recent decline even before a
    slower average has turned down). Returns None if there isn't enough
    daily history yet."""
    if daily_df is None or daily_df.empty or len(daily_df) < 50:
        return None
    payload = compute_chart_payload(daily_df)
    close = _last_valid(payload["close"])
    sma50 = _last_valid(payload["sma50"])
    if close is None or sma50 is None:
        return None

    below_sma50 = close < sma50
    closes = [v for v in payload["close"] if v is not None]
    sharp_recent_decline = len(closes) >= 11 and closes[-11] and (closes[-1] - closes[-11]) / closes[-11] < -0.05

    return not (below_sma50 or sharp_recent_decline)


def score_universe_swing(ohlc: dict) -> pd.DataFrame:
    """Runs swing_indicator_score across every ticker in `ohlc` ({symbol:
    daily OHLCV DataFrame}) -- meant for the full daily universe fetch
    (run_daily.py), reusing its already-fetched OHLC rather than a separate
    fetch. Returns a DataFrame [symbol, score, label, last_price], sorted
    best-to-worst. Skips tickers with too little history rather than erroring."""
    rows = []
    for symbol, df in ohlc.items():
        if df is None or df.empty or len(df) < 30:
            continue
        s = swing_indicator_score(compute_chart_payload(df))
        if s:
            rows.append({"symbol": symbol, "score": s["score"], "label": s["label"], "last_price": s["close"]})
    return pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True) if rows else pd.DataFrame()


def _today_bars_and_rvol(multi_day_df: pd.DataFrame, min_bars: int, min_avg_bar_volume: float, lookback_days: int = 20):
    """Shared prep for the three universe scorers below: splits a multi-day
    intraday fetch (e.g. get_intraday_ohlc(..., period='1mo')) into just
    today's bars plus a time-of-day RVOL reading for the latest bar.
    Returns (today_df, rvol) or (None, None) if it fails either liquidity
    gate -- `min_bars` needs enough of today's session for RSI/ADX/
    Stochastic(14) to mean something, `min_avg_bar_volume` needs real
    per-bar trading activity, not just a loose daily-average liquidity pass."""
    if multi_day_df is None or multi_day_df.empty:
        return None, None
    today = multi_day_df.index.normalize().max()
    today_df = multi_day_df[multi_day_df.index.normalize() == today]
    if len(today_df) < min_bars or today_df["volume"].tail(6).mean() < min_avg_bar_volume:
        return None, None
    rvol = compute_time_of_day_rvol(multi_day_df, lookback_days=lookback_days)
    return today_df, rvol


def score_universe_intraday(multi_day_ohlc: dict, min_bars: int = 15, min_avg_bar_volume: float = 1000.0) -> pd.DataFrame:
    """Runs intraday_indicator_score across every ticker in `multi_day_ohlc`
    ({symbol: intraday 5-min OHLCV DataFrame spanning MULTIPLE sessions, e.g.
    get_intraday_ohlc(..., period='1mo')}) -- the extra history feeds
    time-of-day RVOL (see compute_time_of_day_rvol); only today's bars are
    used for the indicator computation itself (see intraday_indicator_score's
    docstring for why real same-day bars matter). Returns a DataFrame
    [symbol, score, label, last_price], sorted best-to-worst."""
    rows = []
    for symbol, full_df in multi_day_ohlc.items():
        today_df, rvol = _today_bars_and_rvol(full_df, min_bars, min_avg_bar_volume)
        if today_df is None:
            continue
        i = intraday_indicator_score(compute_chart_payload(today_df), rvol_tod=rvol)
        if i:
            rows.append({"symbol": symbol, "score": i["score"], "label": i["label"], "last_price": i["close"]})
    return pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True) if rows else pd.DataFrame()


def score_universe_volume_intensity(multi_day_ohlc: dict, min_bars: int = 15) -> pd.DataFrame:
    """How hard each stock is trading right now vs the rest of today's
    intraday-liquid universe -- 'volume intensity', not RVOL (RVOL compares
    a stock against ITS OWN history; this ranks stocks against EACH OTHER
    today, which is what "compare with the max-volume stock" means). Same
    multi-day fetch as score_universe_intraday; only today's bars are used.

    Ranked by TURNOVER (price * volume, i.e. rupees actually changing hands
    -- what NSE itself calls "most active by value"), not raw share count.
    Raw share count alone isn't comparable across stocks: a 15-rupee stock
    trading 50 lakh shares would out-rank a 3,000-rupee stock trading a
    genuinely huge 8,000 shares, even though far more money moved in the
    second one. Turnover is the apples-to-apples version; raw volume fields
    are kept alongside it for share-count context only.

    Also includes `time_of_day_avg_volume_per_sec` and
    `time_of_day_std_volume_per_sec` (see compute_time_of_day_avg_rate) --
    the live spike detector on /live-spikes reads these as its fallback
    noise-band baseline (mean + k*std) whenever today's own session doesn't
    have enough tick history to average reliably (early in the day, or any
    time shortly after a service restart), matched to WHATEVER time of day
    this precompute cycle happens to run at (it's re-run every ~15 min
    during market hours), not fixed to market open.

    Returns a DataFrame [symbol, last_5m_turnover, today_total_turnover,
    avg_5m_turnover_today, last_5m_volume, today_total_volume,
    avg_5m_volume_today, time_of_day_avg_volume_per_sec,
    time_of_day_std_volume_per_sec, last_price], sorted by
    today_total_turnover descending -- row 0 is today's turnover leader."""
    rows = []
    for symbol, full_df in multi_day_ohlc.items():
        if full_df is None or full_df.empty:
            continue
        today = full_df.index.normalize().max()
        today_df = full_df[full_df.index.normalize() == today]
        if len(today_df) < min_bars:
            continue
        bar_turnover = today_df["close"] * today_df["volume"]
        tod_avg_rate, tod_std_rate = compute_time_of_day_avg_rate(full_df)
        rows.append({
            "symbol": symbol,
            "last_5m_turnover": float(bar_turnover.iloc[-1]),
            "today_total_turnover": float(bar_turnover.sum()),
            "avg_5m_turnover_today": float(bar_turnover.mean()),
            "last_5m_volume": float(today_df["volume"].iloc[-1]),
            "today_total_volume": float(today_df["volume"].sum()),
            "avg_5m_volume_today": float(today_df["volume"].mean()),
            "time_of_day_avg_volume_per_sec": tod_avg_rate,
            "time_of_day_std_volume_per_sec": tod_std_rate,
            "last_price": float(today_df["close"].iloc[-1]),
        })
    return pd.DataFrame(rows).sort_values("today_total_turnover", ascending=False).reset_index(drop=True) if rows else pd.DataFrame()


def score_universe_pressure(multi_day_ohlc: dict, sentiment: dict = None, min_bars: int = 15, min_avg_bar_volume: float = 1000.0) -> pd.DataFrame:
    """Runs market_pressure_score across every ticker in `multi_day_ohlc`
    (same multi-day fetch and liquidity gates as score_universe_intraday --
    see that function's docstring). `sentiment` is the same
    {symbol: {"sentiment_score": ...}} dict run_daily.py already builds via
    signals.sentiment.score_by_ticker -- feeds the news-sentiment component.
    Returns a DataFrame [symbol, total, label, emoji, last_price, entry,
    target, stop], sorted highest-pressure-first, for a home-page "top
    stocks by Market Pressure" ranking and as a portfolio-builder candidate
    source (entry/target/stop only populated for a Bullish/Strong-bullish
    read -- see market_pressure_score)."""
    sentiment = sentiment or {}
    rows = []
    for symbol, full_df in multi_day_ohlc.items():
        today_df, rvol = _today_bars_and_rvol(full_df, min_bars, min_avg_bar_volume)
        if today_df is None:
            continue
        sent = sentiment.get(symbol, {}).get("sentiment_score")
        mp = market_pressure_score(compute_chart_payload(today_df), sentiment_score=sent, rvol_tod=rvol)
        if mp:
            rows.append({
                "symbol": symbol, "total": mp["total"], "label": mp["label"], "emoji": mp["emoji"], "last_price": mp["close"],
                "entry": mp["entry"], "target": mp["target"], "stop": mp["stop"],
            })
    return pd.DataFrame(rows).sort_values("total", ascending=False).reset_index(drop=True) if rows else pd.DataFrame()


def score_universe_breakouts(multi_day_ohlc: dict, daily_ohlc: dict = None, min_bars: int = 15, min_avg_bar_volume: float = 1000.0) -> pd.DataFrame:
    """Runs breakout_confirmation_signal across every ticker in
    `multi_day_ohlc` (same multi-day fetch and liquidity gates as
    score_universe_intraday), keeping only the ones that hit STRONG BUY --
    a fully confirmed, trend-following breakout. REVERSAL BUY (high risk)
    verdicts are deliberately NOT included here -- counter-trend setups are
    a different, higher-risk strategy that needs manual judgment, not
    automated inclusion in the Confirmed Breakouts list or Portfolio
    Builder. `daily_ohlc` ({symbol: daily OHLCV DataFrame}, e.g. run_daily.py's
    own daily fetch) feeds the daily-trend veto -- strongly recommended;
    without it, a stock in a multi-day downtrend can pass as a "confirmed
    breakout" on nothing but a dead-cat bounce off a tiny intraday
    resistance level. Returns a DataFrame [symbol, resistance, entry,
    target, stop, last_price], sorted by how far price has moved past its
    entry (the strongest confirmations first)."""
    daily_ohlc = daily_ohlc or {}
    rows = []
    for symbol, full_df in multi_day_ohlc.items():
        today_df, rvol = _today_bars_and_rvol(full_df, min_bars, min_avg_bar_volume)
        if today_df is None:
            continue
        daily_df_sym = daily_ohlc.get(symbol) if daily_ohlc else None
        daily_trend = _daily_trend_bullish(daily_df_sym)
        daily_highs = daily_df_sym["high"].tolist() if daily_df_sym is not None and not daily_df_sym.empty else None
        b = breakout_confirmation_signal(compute_chart_payload(today_df), daily_trend_bullish=daily_trend, rvol_tod=rvol, daily_highs=daily_highs)
        if b and b["verdict"] == "STRONG BUY":
            rows.append({
                "symbol": symbol, "resistance": round(b["resistance"], 2), "entry": round(b["entry"], 2),
                "target": round(b["target"], 2), "stop": round(b["stop"], 2), "last_price": round(b["entry"], 2),
            })
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["breakout_pct"] = (df["entry"] - df["resistance"]) / df["resistance"] * 100
    return df.sort_values("breakout_pct", ascending=False).drop(columns="breakout_pct").reset_index(drop=True)


def score_universe_range_trading(multi_day_ohlc: dict, daily_ohlc: dict = None, sentiment: dict = None, today=None, min_bars: int = 15, min_avg_bar_volume: float = 1000.0, min_range_day_frequency_pct: float = 75.0, min_confidence_pct: float = 75.0, min_prediction_accuracy_pct: float = 70.0) -> pd.DataFrame:
    """Runs range_trading_signal across every ticker in `multi_day_ohlc`
    (same multi-day fetch and liquidity gates as score_universe_intraday),
    keeping only the ones currently reading "BUY near support" -- a stock
    genuinely ranging on low ADX, in a tight band, with price sitting near
    the bottom of that band right now. EXPERIMENTAL, NOT backtested (see
    range_trading_signal).

    Also runs swing_day_assessment for each (if `daily_ohlc` -- e.g.
    run_daily.py's own daily fetch -- is supplied), checking that "quiet
    range" read against the stock's own 5-year history: recent volatility
    clustering (backtest-validated), day-of-week/month seasonality
    (weakly/not validated), and today's news volume (unvalidated) via
    `sentiment` (e.g. signals.sentiment.score_by_ticker's output). `today`
    (a date) feeds the weekday/month lookup -- defaults to the daily
    data's own last date if not supplied.

    THREE structural gates, all applied even if today's intraday read says
    "BUY near support" -- none of them are about today's snapshot, all are
    about whether this stock's own long-run behavior actually supports the
    trade:
      1. Feasibility: fewer than `min_range_day_frequency_pct` (default
         75%) of its days over the last 5 years were a genuine range day
         (<3% daily range) -- "this stock usually swings, it just happens
         to be quiet right now."
      2. Trend: _daily_trend_bullish on the full daily history says NO --
         price below its own 50-day average, or a sharp (>5%) decline in
         the last 10 trading days. Feasibility/confidence are purely about
         range-WIDTH, not direction; a stock can post a tiny daily range
         every day while grinding steadily lower for weeks. "Rising on the
         whole," not a day-by-day requirement, by explicit request.
      3. Confidence: below `min_confidence_pct` (default 75% -- lowered
         from an earlier 90% once the ACF-sweep formula spread scoring
         across more factors, making a 90% joint read of "everything
         simultaneously quiet" nearly unreachable; 75% is still a real
         margin above the raw feasibility gate, just an achievable one) -- by
         explicit request for a SAFER margin than the raw feasibility gate
         alone gives; a stock can clear feasibility/trend and still be
         reading elevated swing risk (see swing_day_assessment) for today
         specifically.
      4. Prediction accuracy: below `min_prediction_accuracy_pct` (default
         70%, universe median ~78.5%) OR unknown -- expected_range_pct
         (see swing_day_assessment's prediction_accuracy_pct) has to have
         PROVEN itself, out-of-sample, landing within a reasonable
         tolerance (0.5x-1.5x) of what actually happened at least this
         often for this exact stock. UNLIKE the other three gates, a data
         gap here is EXCLUDED, not kept -- by explicit request
         ("backtested with a proven accuracy," not "proven or
         unverified"); this gate asserts a positive claim a None hasn't
         earned, not a negative one an unknown could still be innocent of.
    Stocks with no 5yr history available (daily_ohlc missing/too short)
    are kept rather than penalized for a data gap on gates 1-3; gate 4 is
    the sole exception (see above).

    Returns a DataFrame [symbol, range_high, range_low, range_width_pct,
    position_in_range_pct, entry, target, stop, last_price,
    expected_range_pct, range_trading_confidence_pct,
    range_day_frequency_pct, trend_1mo_pct, prediction_accuracy_pct,
    swing_day_label, hottest_time_slot], sorted by
    range_trading_confidence_pct descending (most-confidently-a-real-
    range-day first) when swing context is available, else by
    position_in_range_pct ascending."""
    daily_ohlc = daily_ohlc or {}
    sentiment = sentiment or {}
    rows = []
    for symbol, full_df in multi_day_ohlc.items():
        today_df, _rvol = _today_bars_and_rvol(full_df, min_bars, min_avg_bar_volume)
        if today_df is None:
            continue
        r = range_trading_signal(compute_chart_payload(today_df))
        if r and r["verdict"] == "BUY near support":
            daily_df_sym = daily_ohlc.get(symbol)
            article_count = sentiment.get(symbol, {}).get("article_count", 0)
            swing = swing_day_assessment(daily_df_sym, intraday_multi_day_df=full_df, today=today, article_count=article_count, symbol=symbol) if daily_df_sym is not None else None
            # Structural feasibility gate: if 5yr history says this stock
            # isn't OVERWHELMINGLY a range stock (range days <
            # min_range_day_frequency_pct of the time), a
            # quiet reading today isn't enough on its own -- exclude it
            # rather than let today's snapshot override the stock's own
            # long-run character. A stock with no 5yr history available
            # (daily_ohlc missing/too short) is kept, not penalized for a
            # data gap -- swing stays None in that case.
            if swing and swing["range_day_frequency_pct"] < min_range_day_frequency_pct:
                continue
            # Trend gate: feasibility/confidence are purely about
            # range-WIDTH, not direction -- a stock can post a tiny daily
            # range every day while still grinding steadily lower over
            # weeks. Reuses _daily_trend_bullish (the SAME check
            # breakout_confirmation_signal already vetoes counter-trend
            # setups with) against the FULL daily history just fetched --
            # "rising on the whole" (price above its own 50-day average,
            # no sharp recent decline), not a day-by-day monotonic-rise
            # requirement. By explicit request: buying "support" in a
            # stock that's actually falling isn't a range trade, it's
            # catching a falling knife with extra steps. Kept if trend
            # data is unavailable, same as the feasibility gate above.
            daily_trend = _daily_trend_bullish(daily_df_sym) if daily_df_sym is not None else None
            if daily_trend is False:
                continue
            # Confidence gate: a safer margin than feasibility/trend alone
            # give, by explicit request -- a stock can clear both of those
            # and still be reading elevated swing risk for TODAY
            # specifically (see swing_day_assessment). Kept if swing
            # context is unavailable, same reasoning as the other two gates.
            if swing and swing["range_trading_confidence_pct"] < min_confidence_pct:
                continue
            # Prediction-accuracy gate: UNLIKE the other three gates, a
            # data gap here is EXCLUDED, not kept -- by explicit request
            # ("backtested with a proven accuracy," not "proven or
            # unverified"). The other gates fail open on missing data
            # because they're checking for a NEGATIVE signal (don't show
            # this if it's clearly bad; unknown isn't clearly bad); this
            # one is checking for a POSITIVE claim ("this estimate is
            # proven >=70% accurate") that a None simply hasn't earned yet.
            accuracy = swing.get("prediction_accuracy_pct") if swing else None
            if accuracy is None or accuracy < min_prediction_accuracy_pct:
                continue
            row = {
                "symbol": symbol, "range_high": r["range_high"], "range_low": r["range_low"],
                "range_width_pct": r["range_width_pct"], "position_in_range_pct": r["position_in_range_pct"],
                "entry": r["entry"], "target": r["target"], "stop": r["stop"], "last_price": r["entry"],
            }
            if swing:
                # expected_range_pct is ALREADY the calibrated, widened
                # ("safer") band width (see swing_day_assessment) -- split
                # symmetrically around entry: honest simplification, there's
                # no directional signal here to lean the range one way, so
                # this is a fair "how far either side" read, not a claim the
                # day is equally likely to move up vs down.
                half_range = r["entry"] * swing["expected_range_pct"] / 200
                row.update({
                    "expected_range_pct": swing["expected_range_pct"],
                    "expected_low": round(r["entry"] - half_range, 2),
                    "expected_high": round(r["entry"] + half_range, 2),
                    "range_trading_confidence_pct": swing["range_trading_confidence_pct"],
                    "range_day_frequency_pct": swing["range_day_frequency_pct"],
                    "prediction_accuracy_pct": accuracy,
                    "trend_1mo_pct": swing.get("trend_1mo_pct"),
                    "swing_day_label": swing["label"],
                    "hottest_time_slot": swing.get("hottest_time_slot"),
                })
            rows.append(row)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    # Grouped sort: today's confidence descending first, then feasibility
    # (5yr range-day frequency) descending, then price ascending (cheaper
    # entries surface first within an otherwise-tied group) -- falls back
    # to position_in_range_pct ascending when no swing context is available
    # at all (daily_ohlc wasn't supplied).
    if "range_day_frequency_pct" in df.columns:
        return df.sort_values(
            ["range_trading_confidence_pct", "range_day_frequency_pct", "entry"],
            ascending=[False, False, True],
        ).reset_index(drop=True)
    return df.sort_values("position_in_range_pct", ascending=True).reset_index(drop=True)
