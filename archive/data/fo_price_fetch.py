"""OHLC + Open Interest fetcher for futures/commodities/options via Kite.
Small curated universes (see data/fo_universe.py) keep this well within
Kite's historical-data rate limit -- the same constraint that ruled Kite out
for the full 2,000+ stock equity pipeline doesn't apply here."""
import time

from common.utils import get_logger

log = get_logger(__name__)


def get_ohlc_with_oi(kite, contracts: list, days: int = 60) -> dict:
    """contracts: [{symbol, token, ...}]. Returns {symbol: DataFrame[open,high,low,close,volume,oi]}."""
    import pandas as pd
    from datetime import datetime, timedelta

    end = datetime.now()
    start = end - timedelta(days=days)
    result = {}
    for c in contracts:
        try:
            candles = kite.historical_data(c["token"], start, end, "day", oi=True)
            if not candles:
                continue
            df = pd.DataFrame(candles).set_index("date")
            result[c["symbol"]] = df
            time.sleep(0.35)
        except Exception as e:
            log.warning("OHLC+OI fetch failed for %s: %s", c["symbol"], e)
    return result


def get_quotes_with_oi(kite, contracts: list, exchange: str) -> dict:
    """Live quote (includes OI + buy/sell order-book quantities) for a list
    of contracts, batched. buy_quantity/sell_quantity are REAL pending
    order-book totals from Kite (bid side vs ask side depth), not a
    close-position proxy -- and unlike historical_data, quote() isn't
    subject to the per-instrument rate limit, so this scales fine even to
    the full equity universe if needed. Returns {symbol: {'last_price',
    'oi', 'volume', 'buy_quantity', 'sell_quantity', 'buy_pct'}}."""
    instruments = [f"{exchange}:{c['symbol']}" for c in contracts]
    result = {}
    batch_size = 200
    for i in range(0, len(instruments), batch_size):
        batch = instruments[i : i + batch_size]
        try:
            data = kite.quote(batch)
            for k, v in data.items():
                sym = k.split(":")[1]
                buy_q, sell_q = v.get("buy_quantity", 0) or 0, v.get("sell_quantity", 0) or 0
                total = buy_q + sell_q
                result[sym] = {
                    "last_price": v.get("last_price"), "oi": v.get("oi", 0), "volume": v.get("volume", 0),
                    "buy_quantity": buy_q, "sell_quantity": sell_q,
                    "buy_pct": round(buy_q / total * 100, 1) if total > 0 else None,
                }
        except Exception as e:
            log.warning("Quote+OI batch failed: %s", e)
    return result
