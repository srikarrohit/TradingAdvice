"""Scores institutional conviction: per-ticker bulk/block deal accumulation, and
a market-wide FII/DII risk-on/risk-off tilt applied uniformly to every ticker."""
import numpy as np
import pandas as pd


def fii_dii_tilt(fii_dii: dict) -> float:
    """Market-wide tilt in roughly [-1, 1] from combined institutional net flow.
    Scaled by INR 2000cr as a rough 'strong day' reference point."""
    if not fii_dii:
        return 0.0
    net = fii_dii.get("fii_net", 0.0) + fii_dii.get("dii_net", 0.0)
    return float(np.clip(net / 2000.0, -1, 1))


def bulk_block_scores(deals: pd.DataFrame) -> dict:
    """Returns {symbol: score in [-1, 1]} from same-day bulk/block deal activity:
    net buy-side quantity share, weighted up for block deals (larger, more
    deliberate institutional trades) over bulk deals."""
    if deals is None or deals.empty:
        return {}

    deals = deals.copy()
    deals["quantity"] = pd.to_numeric(deals["quantity"], errors="coerce").fillna(0)
    deals["weight"] = deals["deal_type"].map({"block": 1.5, "bulk": 1.0}).fillna(1.0)
    deals["signed_qty"] = np.where(
        deals["buy_sell"].str.contains("BUY", na=False), 1, np.where(deals["buy_sell"].str.contains("SELL", na=False), -1, 0)
    ) * deals["quantity"] * deals["weight"]

    grouped = deals.groupby("symbol").agg(net_signed=("signed_qty", "sum"), gross=("quantity", "sum"))
    grouped = grouped[grouped["gross"] > 0]
    grouped["score"] = np.clip(grouped["net_signed"] / grouped["gross"], -1, 1)

    return {sym: float(row.score) for sym, row in grouped.iterrows()}
