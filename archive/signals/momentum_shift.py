"""Detects momentum ACCELERATING or FADING right now, by comparing two
consecutive recent 5-minute bars -- distinct from the scalp signal (which
looks at a window's net move) and the intraday signal (which looks at the
full first hour). This catches a shift in real time, works any time during
the day (rolling), and doesn't try to predict anything before it happens."""
import numpy as np
import pandas as pd

from common.utils import get_logger, load_config

log = get_logger(__name__)


def _classify_shift(prior_return: float, recent_return: float, shift_threshold: float) -> str:
    shift = recent_return - prior_return
    if recent_return > 0 and shift > shift_threshold:
        return "ACCELERATING UP"
    if recent_return > 0 and shift < -shift_threshold:
        return "LOSING STEAM"
    if recent_return < 0 and shift < -shift_threshold:
        return "ACCELERATING DOWN"
    if recent_return < 0 and shift > shift_threshold:
        return "REVERSING UP"
    return "STEADY"


def _classify_volume_price(volume_percentile: float, bar_return_pct: float,
                            strong_move_pct: float = 0.25, quiet_move_pct: float = 0.05) -> tuple:
    """Volume alone isn't a signal -- it only means something read against the
    price move it came with. High volume backing a strong move is conviction;
    high volume with price going nowhere is absorption (someone big is
    quietly taking the other side); a strong move on thin volume is a weak,
    easily-reversed print. `volume_percentile` is this stock's volume rank
    among all stocks fetched this bar (0-1); `strong_move_pct`/`quiet_move_pct`
    are 5-min-bar return thresholds. Returns (label, css_class) -- no emoji
    here so the CSV stays plain ASCII; the dashboard maps css_class to an
    icon/badge at render time."""
    high_vol = volume_percentile >= 0.75
    low_vol = volume_percentile <= 0.25
    strong_move = abs(bar_return_pct) >= strong_move_pct
    quiet_move = abs(bar_return_pct) < quiet_move_pct

    if high_vol and strong_move and bar_return_pct > 0:
        return "Strong buying interest", "good"
    if high_vol and strong_move and bar_return_pct < 0:
        return "Strong selling pressure", "bad"
    if high_vol and quiet_move:
        return "Possible absorption", "caution"
    if low_vol and not quiet_move:
        return "Weak participation", "caution"
    return "Normal", "neutral"


def market_volume_pulse(last_bars: dict) -> dict:
    """Aggregates the single most-recent 5-min bar across every ticker fetched
    (the full universe, not just momentum-shift candidates) into one
    market-wide "how is the tape moving right now" snapshot: total volume on
    up-bars (close >= open, counted as buy-side) vs down-bars (sell-side),
    plus a per-symbol breakdown -- including a volume+price read (see
    _classify_volume_price) -- so the dashboard can show which specific names
    are seeing the heaviest buy/sell volume this bar, and whether that volume
    actually means conviction, absorption, or just noise.

    Returns {"summary": {...}, "by_symbol": [{"symbol", "volume", "side",
    "bar_return_pct", "price", "signal", "signal_class"}, ...]} -- empty
    summary/by_symbol if no bars were available (e.g. market closed)."""
    rows = []
    for symbol, bars in last_bars.items():
        if not bars:
            continue
        bar = bars[-1]
        o, c, vol = bar.get("open"), bar.get("close"), bar.get("volume", 0.0)
        if not o or vol is None:
            continue
        side = "buy" if c >= o else "sell"
        rows.append({
            "symbol": symbol,
            "volume": float(vol),
            "side": side,
            "bar_return_pct": round((c - o) / o * 100, 3),
            "price": float(c),
        })
    return aggregate_pulse_rows(rows)


def aggregate_pulse_rows(rows: list) -> dict:
    """Shared summary+classification math behind market_volume_pulse -- pulled
    out so a genuinely real-time source (data/kite_stream.py's live-tick
    rolling window, not a polled 5-min bar) can produce the exact same
    {"summary", "by_symbol"} shape and feed the same dashboard card, instead
    of re-deriving these definitions in a second place. `rows` is
    [{"symbol", "volume", "side", "bar_return_pct", "price"}, ...] regardless
    of whether "side"/"bar_return_pct" came from a polled bar's open->close
    or a live rolling-window's start->latest price."""
    if not rows:
        return {"summary": {}, "by_symbol": []}

    df = pd.DataFrame(rows)
    buy_volume = float(df.loc[df["side"] == "buy", "volume"].sum())
    sell_volume = float(df.loc[df["side"] == "sell", "volume"].sum())
    total_volume = buy_volume + sell_volume

    df["volume_percentile"] = df["volume"].rank(pct=True)
    classified = df.apply(lambda r: _classify_volume_price(r["volume_percentile"], r["bar_return_pct"]), axis=1)
    df["signal"] = [c[0] for c in classified]
    df["signal_class"] = [c[1] for c in classified]

    summary = {
        "n_symbols": len(df),
        "advancers": int((df["side"] == "buy").sum()),
        "decliners": int((df["side"] == "sell").sum()),
        "buy_volume": buy_volume,
        "sell_volume": sell_volume,
        "buy_volume_pct": round(buy_volume / total_volume * 100, 1) if total_volume > 0 else 50.0,
        "sell_volume_pct": round(sell_volume / total_volume * 100, 1) if total_volume > 0 else 50.0,
        "strong_buying_count": int((df["signal"] == "Strong buying interest").sum()),
        "strong_selling_count": int((df["signal"] == "Strong selling pressure").sum()),
        "absorption_count": int((df["signal"] == "Possible absorption").sum()),
        "weak_participation_count": int((df["signal"] == "Weak participation").sum()),
    }
    return {"summary": summary, "by_symbol": df.to_dict(orient="records")}


def build_momentum_shift_rankings(last_bars: dict, technical: dict, cfg: dict = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    mcfg = cfg.get("momentum_shift", {})
    max_price = mcfg.get("max_price")
    shift_threshold = mcfg.get("shift_threshold_pct", 0.15) / 100
    min_volume_ratio = mcfg.get("min_volume_ratio", 1.2)
    top_n = mcfg.get("top_n", 20)

    rows = []
    for symbol, bars in last_bars.items():
        if len(bars) < 2:
            continue
        tech = technical.get(symbol)
        if not tech or not tech.get("is_liquid", True):
            continue
        price = bars[-1]["close"]
        if max_price and price > max_price:
            continue

        prior, recent = bars[-2], bars[-1]
        prior_return = (prior["close"] - prior["open"]) / prior["open"] if prior["open"] else 0.0
        recent_return = (recent["close"] - recent["open"]) / recent["open"] if recent["open"] else 0.0
        shift = recent_return - prior_return

        avg_bar_volume = (prior["volume"] + recent["volume"]) / 2
        baseline_volume = tech.get("volume_ratio", 1.0)  # day-level ratio, used as a rough baseline
        volume_confirmed = baseline_volume >= min_volume_ratio

        classification = _classify_shift(prior_return, recent_return, shift_threshold)
        if classification == "STEADY":
            continue

        shift_score = float(np.tanh(shift / max(shift_threshold, 0.001)) * (1.0 if volume_confirmed else 0.5))

        rows.append(
            {
                "symbol": symbol,
                "classification": classification,
                "prior_5min_return_pct": round(prior_return * 100, 3),
                "recent_5min_return_pct": round(recent_return * 100, 3),
                "shift_pct": round(shift * 100, 3),
                "price": price,
                "volume_confirmed": volume_confirmed,
                "shift_score": shift_score,
            }
        )

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df["_abs_shift"] = df["shift_score"].abs()
    df = df.sort_values("_abs_shift", ascending=False).drop(columns="_abs_shift").reset_index(drop=True)
    df.insert(0, "rank", range(1, len(df) + 1))
    return df.head(top_n)
