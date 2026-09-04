"""Turns today's confirmed BUY signals into a diversified, risk-sized
allocation for a fixed rupee amount -- entered at runtime on the dashboard,
not a fixed config value. Risk-based position sizing (not equal-weight):
each position is sized off its own entry-to-stop distance so every trade
risks roughly the same rupee amount, then capped so no single name can
dominate the portfolio.

"Diversified" here means spread across distinct, independently-confirmed
signals -- this app has no sector/industry classification data, so it
cannot verify diversification *across sectors*, only across names."""
import math

from common.utils import get_logger

log = get_logger(__name__)


def build_diversified_portfolio(
    candidates: list,
    amount: float,
    risk_pct_per_trade: float = 0.01,
    max_pct_per_stock: float = 0.25,
    max_positions: int = 10,
) -> dict:
    """candidates: list of {"symbol", "entry", "stop", "target", "source"}
    (source e.g. "Confirmed breakout" / "Market Pressure"), already sorted
    strongest-signal-first by the caller -- this function doesn't re-rank,
    it allocates in the order given until the budget or position cap runs out.

    risk_pct_per_trade: fraction of `amount` risked if a position's stop is
    hit (default 1%, a conservative common default -- NOT backtested for
    this app's signals specifically).
    max_pct_per_stock: hard cap on any single position as a fraction of
    `amount`, applied regardless of what risk-sizing alone would allow, so
    a tight stop on one name can't concentrate the whole portfolio into it.

    Returns {"positions": [...], "total_allocated", "total_risk", "cash_remaining",
    "skipped": [{"symbol", "reason"}, ...]}."""
    risk_budget = amount * risk_pct_per_trade
    max_per_stock = amount * max_pct_per_stock

    positions = []
    skipped = []
    remaining = amount
    seen = set()

    for c in candidates:
        if len(positions) >= max_positions:
            break
        symbol = c["symbol"]
        if symbol in seen:
            continue
        seen.add(symbol)

        entry, stop = c.get("entry"), c.get("stop")
        if not entry or entry <= 0:
            skipped.append({"symbol": symbol, "reason": "No valid entry price"})
            continue
        if not stop or stop >= entry:
            skipped.append({"symbol": symbol, "reason": "No valid stop-loss below entry"})
            continue

        risk_per_share = entry - stop
        shares_by_risk = math.floor(risk_budget / risk_per_share) if risk_per_share > 0 else 0
        shares_by_cap = math.floor(max_per_stock / entry)
        shares_by_cash = math.floor(remaining / entry)
        shares = min(shares_by_risk, shares_by_cap, shares_by_cash)

        if shares < 1:
            skipped.append({"symbol": symbol, "reason": f"Even 1 share (₹{entry:.2f}) doesn't fit the remaining budget/risk cap"})
            continue

        cost = shares * entry
        risk_amount = shares * risk_per_share
        remaining -= cost
        positions.append({
            "symbol": symbol,
            "source": c.get("source", ""),
            "entry": round(entry, 2),
            "stop": round(stop, 2),
            "target": round(c["target"], 2) if c.get("target") else None,
            "shares": shares,
            "allocated": round(cost, 2),
            "risk_amount": round(risk_amount, 2),
            "pct_of_portfolio": round(cost / amount * 100, 1),
        })

    total_allocated = sum(p["allocated"] for p in positions)
    total_risk = sum(p["risk_amount"] for p in positions)

    return {
        "positions": positions,
        "total_allocated": round(total_allocated, 2),
        "total_risk": round(total_risk, 2),
        "total_risk_pct": round(total_risk / amount * 100, 2) if amount else 0.0,
        "cash_remaining": round(amount - total_allocated, 2),
        "skipped": skipped,
    }
