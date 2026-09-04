"""Futures screener: reuses the same technical/momentum scoring as equities
(signals/technical.py) applied to futures price series, combined with Open
Interest buildup classification -- a standard, widely-used F&O framework
(price direction x OI direction), not something invented for this project.

IMPORTANT RISK NOTE (surfaced in the output, not just here): futures are
leveraged instruments. Losses can exceed your margin. This is a research
signal, not a position-sizing or risk-management tool -- treat it with at
least as much caution as the equity signals, more given the leverage.
"""
import numpy as np
import pandas as pd

from common.utils import get_logger, load_config
from signals.technical import rsi

log = get_logger(__name__)


def classify_oi_buildup(price_change_pct: float, oi_change_pct: float, threshold: float = 0.5) -> str:
    price_up = price_change_pct > threshold
    price_down = price_change_pct < -threshold
    oi_up = oi_change_pct > threshold
    oi_down = oi_change_pct < -threshold

    if price_up and oi_up:
        return "LONG BUILDUP"
    if price_down and oi_up:
        return "SHORT BUILDUP"
    if price_up and oi_down:
        return "SHORT COVERING"
    if price_down and oi_down:
        return "LONG UNWINDING"
    return "NEUTRAL"


def _technical_score(close: pd.Series, volume: pd.Series) -> float:
    """Same formula as signals/technical.py's score_ticker, inlined here
    since futures DataFrames come from a different fetch path (Kite OI
    history) than the equity OHLC dict -- avoids forcing an awkward shared
    interface between two structurally different data sources."""
    if len(close) < 25:
        return 0.0
    mom_5 = close.iloc[-1] / close.iloc[-6] - 1 if len(close) > 6 else 0.0
    mom_20 = close.iloc[-1] / close.iloc[-21] - 1 if len(close) > 21 else 0.0
    r = rsi(close)
    rsi_component = np.clip((r - 50) / 50, -1, 1)
    if r > 75:
        rsi_component *= 0.3
    avg_vol_20 = volume.tail(20).mean() if not volume.empty else 0
    vol_ratio = (volume.iloc[-1] / avg_vol_20) if avg_vol_20 > 0 else 1.0
    vol_spike = np.clip((vol_ratio - 1) / 3, -0.5, 1.0)
    return float(np.clip(0.45 * np.tanh(mom_20 * 4) + 0.25 * np.tanh(mom_5 * 6) + 0.20 * rsi_component + 0.10 * vol_spike, -1, 1))


def build_futures_rankings(ohlc_with_oi: dict, contracts: list, cfg: dict = None, quotes: dict = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    fcfg = cfg.get("futures", {})
    oi_weight = fcfg.get("oi_weight", 0.4)
    buy_threshold = fcfg.get("buy_threshold", 0.2)
    sell_threshold = fcfg.get("sell_threshold", -0.2)
    contract_meta = {c["symbol"]: c for c in contracts}
    quotes = quotes or {}

    rows = []
    for symbol, df in ohlc_with_oi.items():
        df = df.dropna(how="all")
        if len(df) < 25 or "oi" not in df.columns:
            continue

        close, volume, oi = df["close"], df["volume"], df["oi"]
        technical_score = _technical_score(close, volume)

        price_change_pct = float((close.iloc[-1] / close.iloc[-2] - 1) * 100) if len(close) > 1 else 0.0
        oi_change_pct = float((oi.iloc[-1] / oi.iloc[-2] - 1) * 100) if len(oi) > 1 and oi.iloc[-2] > 0 else 0.0
        buildup = classify_oi_buildup(price_change_pct, oi_change_pct)

        buildup_score = {"LONG BUILDUP": 1.0, "SHORT COVERING": 0.5, "SHORT BUILDUP": -1.0, "LONG UNWINDING": -0.5, "NEUTRAL": 0.0}[buildup]
        composite = (1 - oi_weight) * technical_score + oi_weight * buildup_score

        signal = "BUY" if composite > buy_threshold else ("SELL" if composite < sell_threshold else "HOLD")
        meta = contract_meta.get(symbol, {})
        quote = quotes.get(symbol, {})

        rows.append({
            "symbol": symbol, "name": meta.get("name", symbol), "is_index": meta.get("is_index", False),
            "signal": signal, "composite_score": composite, "technical_score": technical_score,
            "oi_buildup": buildup, "price_change_pct": round(price_change_pct, 2),
            "oi_change_pct": round(oi_change_pct, 2), "last_price": float(close.iloc[-1]),
            "open_interest": float(oi.iloc[-1]), "expiry": str(meta.get("expiry", "")),
            "lot_size": meta.get("lot_size", ""),
            "buy_pct": quote.get("buy_pct"), "sell_pct": (100 - quote["buy_pct"]) if quote.get("buy_pct") is not None else None,
        })

    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).sort_values("composite_score", ascending=False).reset_index(drop=True)
    df.insert(0, "rank", range(1, len(df) + 1))
    return df
