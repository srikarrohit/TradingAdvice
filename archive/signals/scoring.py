"""Combines technical + sentiment + flow + opening-range components into one
ranked, transparent composite score. Every row shows its component breakdown
-- no unexplained picks."""
from datetime import datetime, time as dtime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from common.utils import get_logger, load_config
from signals.flows import bulk_block_scores, fii_dii_tilt

log = get_logger(__name__)

IST = ZoneInfo("Asia/Kolkata")
MARKET_OPEN = dtime(9, 15)
MARKET_CLOSE = dtime(15, 30)
FIRST_HOUR_END = dtime(10, 15)


def estimate_eod_return_pct(intrahour_return_pct: float, now_ist: datetime = None, damping: float = 0.35) -> float:
    """ESTIMATE, not a validated forecast -- there's no backtested model
    behind this specific number, only for relative ranking (intraday_score).
    Projects the first-hour rate of change forward through the remaining
    session, damped because momentum is well-documented to decay rather than
    persist linearly all day (an undamped linear extrapolation would
    overstate the move substantially). Returns 0.0 outside market hours or
    before the first hour has completed -- there's nothing to project from."""
    now_ist = now_ist or datetime.now(IST)
    now_t = now_ist.time()
    if now_t < FIRST_HOUR_END or now_t > MARKET_CLOSE:
        return 0.0

    today = now_ist.date()
    close_dt = datetime.combine(today, MARKET_CLOSE, tzinfo=IST)
    remaining_minutes = max(0.0, (close_dt - now_ist).total_seconds() / 60)

    rate_per_minute = intrahour_return_pct / 60.0  # first hour = 60 minutes
    projected_continuation = rate_per_minute * remaining_minutes * damping
    return round(intrahour_return_pct + projected_continuation, 3)


def classify_signal(score: float, buy_threshold: float, sell_threshold: float) -> str:
    """Simple 3-way label on top of the numeric score, since a bare number
    isn't an actionable signal by itself. SELL means a confirmed bearish
    pattern (sell if held / short candidate), not just "not a buy"."""
    if score > buy_threshold:
        return "BUY"
    if score < sell_threshold:
        return "SELL"
    return "HOLD"


def top_and_bottom(df: pd.DataFrame, score_col: str, n: int) -> pd.DataFrame:
    """Returns the best n//2 and worst n//2 rows by score_col, re-sorted best
    to worst -- a plain .head(n) on a descending sort only ever shows BUY
    candidates and never surfaces the bearish (SELL) end of the distribution.
    The original full-universe `rank` (1..len(full_universe)) is kept as
    `universe_rank`; `rank` is renumbered 1..len(result) for this display
    list specifically, so the picks table doesn't jump from e.g. 15 to 2037."""
    half = max(1, n // 2)
    top = df.head(half)
    bottom = df.tail(half).iloc[::-1]  # worst-first becomes worst-last when concatenated after top
    combined = pd.concat([top, bottom]).drop_duplicates(subset="symbol")
    combined = combined.sort_values(score_col, ascending=False).reset_index(drop=True)
    if "rank" in combined.columns:
        combined = combined.rename(columns={"rank": "universe_rank"})
    combined.insert(0, "rank", range(1, len(combined) + 1))
    return combined


def build_rankings(technical: dict, sentiment: dict, deals_df: pd.DataFrame, fii_dii: dict, opening_range: dict = None, ml_scores: dict = None, cfg: dict = None, full: bool = False) -> pd.DataFrame:
    """full=True returns every scored ticker (for search), not just the top_n
    saved to the daily picks CSV."""
    cfg = cfg or load_config()
    weights = cfg["scoring"]["weights"]
    top_n = cfg["scoring"]["top_n"]
    ml_blend_weight = cfg.get("ml", {}).get("blend_weight", 0.0) if ml_scores else 0.0
    opening_range = opening_range or {}
    ml_scores = ml_scores or {}

    tilt = fii_dii_tilt(fii_dii)
    deal_scores = bulk_block_scores(deals_df)

    rows = []
    for symbol, tech in technical.items():
        sent = sentiment.get(symbol, {})
        sentiment_score = sent.get("sentiment_score", 0.0)
        sentiment_trend = sent.get("sentiment_trend", 0.0)
        deal_score = deal_scores.get(symbol, 0.0)
        orange = opening_range.get(symbol, {})
        opening_range_score = orange.get("opening_range_score", 0.0)

        rule_composite = (
            weights["technical"] * tech["technical_score"]
            + weights["sentiment"] * sentiment_score
            + weights.get("sentiment_trend", 0.0) * sentiment_trend
            + weights["bulk_block_deals"] * deal_score
            + weights["fii_dii_tilt"] * tilt
            + weights.get("opening_range", 0.0) * opening_range_score
        )

        ml_score = ml_scores.get(symbol)
        composite = (1 - ml_blend_weight) * rule_composite + ml_blend_weight * ml_score if ml_score is not None else rule_composite

        # Target/stop sized off this stock's own realized volatility, scaled
        # to a 5-day horizon (matching what the ML label predicts) --
        # sqrt(5) since a random walk's std dev scales with sqrt(time).
        # Only meaningful for a directional call (BUY/SELL); HOLD gets no
        # target/stop rather than a misleading number in either direction.
        price = tech["last_price"]
        vol_5d = tech.get("volatility_20d", 0.0) * (5 ** 0.5)
        target_price = stop_loss_price = float("nan")

        rows.append(
            {
                "symbol": symbol,
                "composite_score": composite,
                "rule_composite_score": rule_composite,
                "ml_score": ml_score if ml_score is not None else float("nan"),
                "technical_score": tech["technical_score"],
                "sentiment_score": sentiment_score,
                "sentiment_trend": sentiment_trend,
                "bulk_block_score": deal_score,
                "fii_dii_tilt": tilt,
                "opening_range_score": opening_range_score,
                "intrahour_return": orange.get("intrahour_return", 0.0),
                "gap_return": orange.get("gap_return", 0.0),
                "last_price": price,
                "is_liquid": tech.get("is_liquid", True),
                "mom_5d": tech["mom_5d"],
                "mom_20d": tech["mom_20d"],
                "sma_5d": tech.get("sma_5d"),
                "rsi": tech["rsi"],
                "article_count": sent.get("article_count", 0),
                "headlines": " | ".join(sent.get("headlines", [])),
                "buy_pct": tech.get("buy_pct"), "sell_pct": tech.get("sell_pct"),
                "_vol_5d": vol_5d,  # kept only to compute target/stop below, dropped before return
            }
        )

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows).sort_values("composite_score", ascending=False).reset_index(drop=True)
    df.insert(0, "rank", range(1, len(df) + 1))
    if not full:
        df = top_and_bottom(df, "composite_score", top_n)
    buy_threshold = cfg["scoring"].get("buy_threshold", 0.15)
    sell_threshold = cfg["scoring"].get("sell_threshold", -0.15)
    df["signal"] = df["composite_score"].apply(lambda s: classify_signal(s, buy_threshold, sell_threshold))

    is_buy = df["signal"] == "BUY"
    is_sell = df["signal"] == "SELL"
    df["target_price"] = np.where(is_buy, df["last_price"] * (1 + 1.5 * df["_vol_5d"]),
                          np.where(is_sell, df["last_price"] * (1 - 1.5 * df["_vol_5d"]), np.nan))
    df["stop_loss_price"] = np.where(is_buy, df["last_price"] * (1 - 1.0 * df["_vol_5d"]),
                             np.where(is_sell, df["last_price"] * (1 + 1.0 * df["_vol_5d"]), np.nan))
    df = df.drop(columns=["_vol_5d"])
    return df


def build_intraday_rankings(technical: dict, opening_range: dict, sentiment: dict, cfg: dict = None, full: bool = False) -> pd.DataFrame:
    """Separate ranking for same-day trading (entry ~10:20 AM -> 3:30 PM close),
    not the swing-oriented composite above. Leads with confirmed first-hour
    price action instead of multi-day momentum -- see config.yaml
    scoring.intraday_weights for the rationale on each weight. full=True
    returns every ticker with first-hour data, not just the top_n."""
    cfg = cfg or load_config()
    weights = cfg["scoring"]["intraday_weights"]
    top_n = cfg["scoring"]["top_n"]

    rows = []
    for symbol, orange in opening_range.items():
        tech = technical.get(symbol)
        if not tech:
            continue
        sent = sentiment.get(symbol, {})

        mom_1d_component = float(np.tanh(tech.get("mom_1d", 0.0) * 8))
        volume_confirmation = float(np.clip((tech.get("volume_ratio", 1.0) - 1) / 2, 0, 1))

        intraday_score = (
            weights["opening_range"] * orange["opening_range_score"]
            + weights["mom_1d"] * mom_1d_component
            + weights["volume_confirmation"] * volume_confirmation
            + weights["sentiment"] * sent.get("sentiment_score", 0.0)
            + weights.get("sentiment_trend", 0.0) * sent.get("sentiment_trend", 0.0)
        )

        # range_frac is a fraction (e.g. 0.0842 for an 8.42% range), not a
        # percentage -- multiply straight into price, no extra /100. Actual
        # target/stop values (and their direction) are computed AFTER signal
        # classification below, so they always agree with the BUY/SELL/HOLD
        # label instead of using a separate raw-sign threshold that could
        # disagree with it (e.g. a slightly-negative score labelled HOLD but
        # still showing a short-style stop-loss above price).
        range_frac = orange["range_pct"]
        price = tech["last_price"]
        intrahour_return_pct = orange["intrahour_return"] * 100

        rows.append(
            {
                "symbol": symbol,
                "intraday_score": intraday_score,
                "opening_range_score": orange["opening_range_score"],
                "intrahour_return_pct": intrahour_return_pct,
                "gap_return_pct": orange["gap_return"] * 100,
                "range_pct": range_frac * 100,
                "close_position": orange["close_position"],
                "volume_confirmation": volume_confirmation,
                "last_price": price,
                "is_liquid": tech.get("is_liquid", True),
                "est_eod_return_pct": estimate_eod_return_pct(intrahour_return_pct),
                "buy_pct": tech.get("buy_pct"), "sell_pct": tech.get("sell_pct"),
                "_range_frac": range_frac,
            }
        )

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows).sort_values("intraday_score", ascending=False).reset_index(drop=True)
    df.insert(0, "rank", range(1, len(df) + 1))
    if not full:
        df = top_and_bottom(df, "intraday_score", top_n)
    buy_threshold = cfg["scoring"].get("intraday_buy_threshold", 0.35)
    sell_threshold = cfg["scoring"].get("intraday_sell_threshold", -0.35)
    df["signal"] = df["intraday_score"].apply(lambda s: classify_signal(s, buy_threshold, sell_threshold))

    # Target/stop sized off the first hour's own range -- a stock that
    # already moved 8% in an hour needs wider levels than one that moved 1%.
    # 1.5x range for target, 1x range for stop keeps reward:risk > 1. Only
    # populated for BUY (long-style: target above, stop below) and SELL
    # (short-style: target below, stop above) -- HOLD gets neither, since
    # showing a directional level for a "no clear call" stock is the bug.
    is_buy = df["signal"] == "BUY"
    is_sell = df["signal"] == "SELL"
    df["target_price"] = np.where(is_buy, df["last_price"] * (1 + 1.5 * df["_range_frac"]),
                          np.where(is_sell, df["last_price"] * (1 - 1.5 * df["_range_frac"]), np.nan))
    df["stop_loss_price"] = np.where(is_buy, df["last_price"] * (1 - 1.0 * df["_range_frac"]),
                             np.where(is_sell, df["last_price"] * (1 + 1.0 * df["_range_frac"]), np.nan))
    df = df.drop(columns=["_range_frac"])
    return df
