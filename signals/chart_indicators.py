"""Full technical-indicator set for the per-stock chart page (dashboard
/chart/<symbol>). Separate from signals/technical.py, which only needs the
latest value of a handful of indicators to feed the composite score -- this
module computes whole series (Wilder-smoothed where that's the standard
convention) for plotting.
"""
import numpy as np
import pandas as pd

from common.utils import get_logger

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
    Returns a DataFrame [symbol, last_5m_volume, today_total_volume,
    avg_5m_volume_today, last_price], sorted by today_total_volume
    descending -- row 0 is today's volume leader."""
    rows = []
    for symbol, full_df in multi_day_ohlc.items():
        if full_df is None or full_df.empty:
            continue
        today = full_df.index.normalize().max()
        today_df = full_df[full_df.index.normalize() == today]
        if len(today_df) < min_bars:
            continue
        rows.append({
            "symbol": symbol,
            "last_5m_volume": float(today_df["volume"].iloc[-1]),
            "today_total_volume": float(today_df["volume"].sum()),
            "avg_5m_volume_today": float(today_df["volume"].mean()),
            "last_price": float(today_df["close"].iloc[-1]),
        })
    return pd.DataFrame(rows).sort_values("today_total_volume", ascending=False).reset_index(drop=True) if rows else pd.DataFrame()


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
