"""Historical FII/DII and bulk/block deal data for backtesting, via NSE's
historical-reports API. Same resilience pattern as data/flows_fetch.py: NSE's
endpoints are bot-unfriendly and can change without notice, so every call
degrades to an empty result rather than aborting the backtest."""
from io import StringIO

import pandas as pd

from common.utils import get_logger, nse_session

log = get_logger(__name__)


def fetch_historical_bulk_block(from_date, to_date) -> pd.DataFrame:
    """from_date/to_date: datetime.date. Returns columns [date, symbol, deal_type,
    buy_sell, quantity], or an empty frame with those columns on failure."""
    session = nse_session()
    frames = []
    for index, kind in (("bulk_deals", "bulk"), ("block_deals", "block")):
        try:
            resp = session.get(
                "https://www.nseindia.com/api/historical/bulk-block-deals",
                params={
                    "index": index,
                    "from_date": from_date.strftime("%d-%m-%Y"),
                    "to_date": to_date.strftime("%d-%m-%Y"),
                },
                timeout=20,
            )
            resp.raise_for_status()
            data = resp.json().get("data", [])
            if not data:
                continue
            df = pd.DataFrame(data)
            df.columns = [c.strip().upper() for c in df.columns]
            symbol_col = next((c for c in df.columns if "SYMBOL" in c), None)
            date_col = next((c for c in df.columns if "DATE" in c), None)
            side_col = next((c for c in df.columns if "BUY" in c or "SELL" in c), None)
            qty_col = next((c for c in df.columns if "QTY" in c or "QUANTITY" in c), None)
            if not symbol_col or not date_col:
                continue
            frames.append(
                pd.DataFrame(
                    {
                        "date": pd.to_datetime(df[date_col], errors="coerce", dayfirst=True).dt.date,
                        "symbol": df[symbol_col].astype(str).str.strip(),
                        "deal_type": kind,
                        "buy_sell": df[side_col].astype(str).str.upper() if side_col else "UNKNOWN",
                        "quantity": pd.to_numeric(df[qty_col], errors="coerce") if qty_col else 0,
                    }
                )
            )
        except Exception as e:
            log.warning("Historical %s fetch failed for %s..%s, skipping: %s", kind, from_date, to_date, e)

    if not frames:
        return pd.DataFrame(columns=["date", "symbol", "deal_type", "buy_sell", "quantity"])
    return pd.concat(frames, ignore_index=True)
