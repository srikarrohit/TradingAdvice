"""Fetches/caches the F&O (futures + index options) and MCX commodity
instrument universes via Kite -- yfinance doesn't carry NSE F&O or MCX data,
so this segment only works with Kite configured (KITE_* env vars + kite.enabled
doesn't need to be true for the bulk equity pipeline, this reads Kite directly).

Deliberately small, curated universes (major index futures + a fixed list of
liquid stock futures + MCX majors), not "all F&O instruments" -- there are
tens of thousands of option contracts alone (every strike x expiry), and
Kite's historical-data rate limit (~3 req/sec) makes scanning anywhere near
that many impractical, the same constraint that kept Kite out of the main
equity pipeline."""
import os
from datetime import date

from common.utils import ROOT, get_logger, load_config
from data.kite_auth import get_daily_access_token

log = get_logger(__name__)

# Curated liquid stock futures -- deliberately small, not "all F&O stocks"
LIQUID_FUTURES_STOCKS = [
    "RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK", "SBIN", "AXISBANK",
    "KOTAKBANK", "BAJFINANCE", "BHARTIARTL", "ITC", "LT", "MARUTI", "TATASTEEL",
    "TATAMOTORS", "SUNPHARMA", "HINDUNILVR", "ADANIENT", "ADANIPORTS", "ONGC",
    "NTPC", "POWERGRID", "ULTRACEMCO", "ASIANPAINT", "TITAN", "WIPRO", "HCLTECH",
    "M&M", "JSWSTEEL", "COALINDIA",
]
INDEX_FUTURES = ["NIFTY", "BANKNIFTY", "FINNIFTY"]
OPTION_INDICES = ["NIFTY", "BANKNIFTY"]  # index-level PCR/OI only, not per-stock options

MCX_COMMODITIES = ["GOLD", "SILVER", "CRUDEOIL", "NATURALGAS", "COPPER", "ZINC", "ALUMINIUM", "LEAD"]


def _get_kite(cfg: dict = None):
    from kiteconnect import KiteConnect

    cfg = cfg or load_config()
    kcfg = cfg["kite"]
    api_key = os.environ[kcfg["api_key_env"]]
    token = get_daily_access_token(cfg)
    kite = KiteConnect(api_key=api_key)
    kite.set_access_token(token)
    return kite


def _nearest_expiry(instruments: list, name: str, instrument_type: str = "FUT"):
    matches = [i for i in instruments if i["name"] == name and i["instrument_type"] == instrument_type]
    if not matches:
        return None
    today = date.today()
    future_expiries = sorted(set(i["expiry"] for i in matches if i["expiry"] >= today))
    return future_expiries[0] if future_expiries else None


def get_futures_universe(kite=None, cfg: dict = None) -> list:
    """Returns [{symbol, name, token, expiry, lot_size, is_index}] for the
    current/nearest-expiry contract of each name in INDEX_FUTURES + LIQUID_FUTURES_STOCKS."""
    cfg = cfg or load_config()
    kite = kite or _get_kite(cfg)
    instruments = kite.instruments("NFO")

    result = []
    for name in INDEX_FUTURES + LIQUID_FUTURES_STOCKS:
        expiry = _nearest_expiry(instruments, name, "FUT")
        if not expiry:
            continue
        match = next((i for i in instruments if i["name"] == name and i["instrument_type"] == "FUT" and i["expiry"] == expiry), None)
        if match:
            result.append({
                "symbol": match["tradingsymbol"], "name": name, "token": match["instrument_token"],
                "expiry": expiry, "lot_size": match["lot_size"], "is_index": name in INDEX_FUTURES,
            })
    log.info("Futures universe: %d contracts (%d index, %d stock)", len(result), sum(r["is_index"] for r in result), sum(not r["is_index"] for r in result))
    return result


def get_commodities_universe(kite=None, cfg: dict = None) -> list:
    cfg = cfg or load_config()
    kite = kite or _get_kite(cfg)
    instruments = kite.instruments("MCX")

    result = []
    for name in MCX_COMMODITIES:
        expiry = _nearest_expiry(instruments, name, "FUT")
        if not expiry:
            continue
        match = next((i for i in instruments if i["name"] == name and i["instrument_type"] == "FUT" and i["expiry"] == expiry), None)
        if match:
            result.append({"symbol": match["tradingsymbol"], "name": name, "token": match["instrument_token"], "expiry": expiry, "lot_size": match["lot_size"]})
    log.info("Commodities universe: %d contracts", len(result))
    return result


def get_option_chain(index_name: str, kite=None, cfg: dict = None) -> list:
    """Returns every CE/PE instrument for `index_name`'s nearest expiry --
    used for index-level PCR/OI aggregation, not per-contract screening."""
    cfg = cfg or load_config()
    kite = kite or _get_kite(cfg)
    instruments = kite.instruments("NFO")

    ce_expiry = _nearest_expiry(instruments, index_name, "CE")
    if not ce_expiry:
        return []
    chain = [i for i in instruments if i["name"] == index_name and i["expiry"] == ce_expiry and i["instrument_type"] in ("CE", "PE")]
    log.info("%s option chain (expiry %s): %d contracts", index_name, ce_expiry, len(chain))
    return chain
