"""Scores the first hour of live trading (09:15-10:15 IST) instead of relying
purely on yesterday's close. A stock that opens flat and grinds higher for an
hour is a more confirmed signal than one implied by stale end-of-day technicals
alone -- this is what lets the pipeline "observe the market for the first
hour, then produce the signal" rather than firing blind at the open."""
import numpy as np

from common.utils import get_logger

log = get_logger(__name__)


def score_all(opening_range: dict, prev_close: dict) -> dict:
    """opening_range: {symbol: {open, high, low, close, volume}} from
    PriceSource.get_opening_range(). prev_close: {symbol: last close before
    today} from the daily OHLC history, used to score the gap too.
    Returns {symbol: {'opening_range_score': float, ...raw stats}}."""
    result = {}
    for symbol, bar in opening_range.items():
        o, h, l, c, v = bar["open"], bar["high"], bar["low"], bar["close"], bar["volume"]
        if o <= 0:
            continue

        intrahour_return = c / o - 1
        range_pct = (h - l) / o if o > 0 else 0.0
        # where the hour closed within its own range: near the high = bullish continuation, near the low = bearish
        close_position = (c - l) / (h - l) if h > l else 0.5

        gap_return = 0.0
        prev = prev_close.get(symbol)
        if prev and prev > 0:
            gap_return = o / prev - 1

        score = np.clip(
            0.5 * np.tanh(intrahour_return * 10) + 0.3 * (close_position - 0.5) * 2 + 0.2 * np.tanh(gap_return * 8),
            -1, 1,
        )

        result[symbol] = {
            "opening_range_score": float(score),
            "intrahour_return": float(intrahour_return),
            "gap_return": float(gap_return),
            "range_pct": float(range_pct),
            "close_position": float(close_position),
        }
    log.info("Opening-range scores computed for %d tickers", len(result))
    return result
