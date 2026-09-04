"""Index-level options positioning signal: Put-Call Ratio (PCR) and Open
Interest change, aggregated across the full option chain for NIFTY/BANKNIFTY.

Deliberately NOT a per-contract "buy this option" screener -- which strike
and expiry to trade depends on risk appetite, time-to-expiry preference, and
IV level in ways a simple ranking can't respons responsibly reduce to a single
answer. This gives a market-wide positioning read (are options traders net
hedged/bearish or net bullish), which is a legitimate, widely-used
sentiment gauge -- PCR > ~1.3 is conventionally read as bullish (excess put
buying = hedging/fear, often contrarian bullish), PCR < ~0.7 as bearish
(excess call buying = greed). These thresholds are rules of thumb from
common F&O practice, not something backtested in this project -- treat them
as a rough read, not a calibrated signal."""
import pandas as pd

from common.utils import get_logger, load_config

log = get_logger(__name__)


def build_options_summary(chain_data: dict, index_name: str, prev_pcr: float = None, cfg: dict = None) -> dict:
    """chain_data: {symbol: {'last_price', 'oi', 'volume'}} for every CE/PE
    in the chain (from data.fo_price_fetch.get_quotes_with_oi), keyed by
    Kite tradingsymbol (which encodes CE/PE in the symbol string)."""
    cfg = cfg or load_config()

    call_oi, put_oi = 0.0, 0.0
    for symbol, data in chain_data.items():
        oi = data.get("oi") or 0
        if symbol.endswith("CE"):
            call_oi += oi
        elif symbol.endswith("PE"):
            put_oi += oi

    if call_oi == 0:
        return {"index": index_name, "pcr": None, "call_oi": call_oi, "put_oi": put_oi, "read": "No data"}

    pcr = put_oi / call_oi
    if pcr > 1.3:
        read = "BULLISH (contrarian) -- high put OI relative to calls, conventionally read as hedging/fear"
    elif pcr < 0.7:
        read = "BEARISH (contrarian) -- high call OI relative to puts, conventionally read as greed/complacency"
    else:
        read = "NEUTRAL -- no strong skew either way"

    pcr_change = round(pcr - prev_pcr, 3) if prev_pcr is not None else None

    return {
        "index": index_name, "pcr": round(pcr, 3), "pcr_change": pcr_change,
        "call_oi": call_oi, "put_oi": put_oi, "read": read,
    }
