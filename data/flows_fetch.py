"""Daily institutional-conviction data: FII/DII net flow (market-wide tilt) and
bulk/block deals (per-ticker). Both are free NSE endpoints that are known to be
finicky about headers/bot-protection, so every call degrades gracefully to an
empty result rather than aborting the whole run."""
from io import StringIO

import pandas as pd

from common.utils import get_logger, load_config, nse_session

log = get_logger(__name__)


def fetch_fii_dii(cfg: dict = None) -> dict:
    """Returns {'fii_net': float, 'dii_net': float} in INR crore, or {} on failure."""
    cfg = cfg or load_config()
    url = cfg["flows"]["fii_dii_url"]
    try:
        session = nse_session()
        resp = session.get(url, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        if not data:
            return {}
        latest = data[0]
        return {
            "fii_net": float(latest.get("fiiBuyValue", 0)) - float(latest.get("fiiSellValue", 0)),
            "dii_net": float(latest.get("diiBuyValue", 0)) - float(latest.get("diiSellValue", 0)),
            "date": latest.get("date"),
        }
    except Exception as e:
        log.warning("FII/DII fetch failed, skipping (market-wide tilt will be neutral): %s", e)
        return {}


def _fetch_deals_csv(url: str, session) -> pd.DataFrame:
    resp = session.get(url, timeout=15)
    resp.raise_for_status()
    df = pd.read_csv(StringIO(resp.text))
    df.columns = [c.strip().upper() for c in df.columns]
    return df


def fetch_bulk_block_deals(cfg: dict = None) -> pd.DataFrame:
    """Returns columns [symbol, deal_type(bulk/block), buy_sell, quantity] -- empty
    DataFrame with the same columns on failure so downstream code doesn't branch."""
    cfg = cfg or load_config()
    fcfg = cfg["flows"]
    session = nse_session()
    frames = []

    for kind, url_key in (("bulk", "bulk_deals_url"), ("block", "block_deals_url")):
        try:
            df = _fetch_deals_csv(fcfg[url_key], session)
            symbol_col = next((c for c in df.columns if "SYMBOL" in c), None)
            side_col = next((c for c in df.columns if "BUY" in c or "SELL" in c.replace("SELLQ", "SELL")), None)
            qty_col = next((c for c in df.columns if "QUANTITY" in c or "QTY" in c), None)
            if not symbol_col:
                continue
            out = pd.DataFrame(
                {
                    "symbol": df[symbol_col].astype(str).str.strip(),
                    "deal_type": kind,
                    "buy_sell": df[side_col].astype(str).str.strip().str.upper() if side_col else "UNKNOWN",
                    "quantity": pd.to_numeric(df[qty_col], errors="coerce") if qty_col else 0,
                }
            )
            frames.append(out)
            log.info("%s deals: %d rows", kind, len(out))
        except Exception as e:
            log.warning("%s deals fetch failed, skipping: %s", kind, e)

    if not frames:
        return pd.DataFrame(columns=["symbol", "deal_type", "buy_sell", "quantity"])
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    print(fetch_fii_dii())
    print(fetch_bulk_block_deals().head())
