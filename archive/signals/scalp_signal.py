"""EXPERIMENTAL, high-risk signal: flags low-priced stocks showing at least a
configurable absolute rupee move (default Rs 1) in a short rolling recent
window, with volume confirmation. Separate from the swing/intraday signals on
purpose -- this is a fundamentally different, noisier, higher-risk bet
(illiquid low-priced names, thin windows, no position-sizing/slippage
protection) and should never be silently blended into the main picks.

Known risks, worth repeating here since this module's whole job is chasing
the pattern that's most associated with them:
- Low-priced NSE stocks are more prone to thin liquidity and manipulated
  pump patterns than the broader universe -- a "surge" here is not
  necessarily genuine momentum.
- A short window (10-15 min) is inherently noisier than the hour-long
  opening-range signal, which itself shows weak backtest edge.
- No slippage/market-impact modeling: buying real size in a thin stock can
  move the price against you enough to erase a Rs 1 target on its own.
"""
import numpy as np
import pandas as pd

from common.utils import get_logger, load_config

log = get_logger(__name__)


def build_scalp_rankings(recent_window: dict, technical: dict, cfg: dict = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    scfg = cfg.get("scalp", {})
    max_price = scfg.get("max_price", 200)
    min_move_rs = scfg.get("min_move_rs", 1.0)
    min_volume_ratio = scfg.get("min_volume_ratio", 1.5)
    top_n = scfg.get("top_n", 20)

    rows = []
    for symbol, bar in recent_window.items():
        tech = technical.get(symbol)
        if not tech or not tech.get("is_liquid", True):
            continue

        o, h, l, c = bar["open"], bar["high"], bar["low"], bar["close"]
        if o <= 0 or o > max_price:
            continue

        move_rs = c - o
        range_rs = h - l
        volume_ratio = tech.get("volume_ratio", 1.0)

        # "Potential" isn't a guarantee -- it's the observed move plus a
        # volatility-scaled extension estimate, so a stock already up Rs 0.60
        # with strong short-term vol can still qualify if it's plausibly
        # headed toward Rs 1+, not just ones that already crossed the line.
        vol_extension = tech.get("volatility_20d", 0.0) * o * 2  # rough same-session extension estimate
        potential_move_rs = move_rs + max(0.0, vol_extension - max(0.0, move_rs))

        meets_bar = move_rs >= min_move_rs or potential_move_rs >= min_move_rs
        has_volume_confirmation = volume_ratio >= min_volume_ratio

        if not (meets_bar and move_rs > 0):
            continue

        scalp_score = float(np.tanh(move_rs / max(o * 0.01, 0.1)) * (1.0 if has_volume_confirmation else 0.5))

        rows.append(
            {
                "symbol": symbol,
                "price": o,
                "current_price": c,
                "move_rs": round(move_rs, 2),
                "range_rs": round(range_rs, 2),
                "potential_move_rs": round(potential_move_rs, 2),
                "volume_ratio": round(volume_ratio, 2),
                "volume_confirmed": has_volume_confirmation,
                "scalp_score": scalp_score,
                "signal": "SCALP BUY" if has_volume_confirmation else "SCALP WATCH (low volume)",
            }
        )

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows).sort_values("scalp_score", ascending=False).reset_index(drop=True)
    df.insert(0, "rank", range(1, len(df) + 1))
    return df.head(top_n)
