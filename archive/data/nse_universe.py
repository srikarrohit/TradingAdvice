"""Fetches/caches the NSE-listed equity master list and builds a company
name -> ticker matcher used to attribute broad news text to specific stocks."""
import re
from io import StringIO
from pathlib import Path

import pandas as pd

from common.utils import ROOT, get_logger, is_fresh, load_config, nse_session

log = get_logger(__name__)

_SUFFIXES = re.compile(
    r"\b(limited|ltd|industries|industry|corp|corporation|company|co|inc|"
    r"enterprises?|holdings?|group|india|technologies?|technology|solutions?|"
    r"services?|international|global|pvt|private)\b\.?",
    re.IGNORECASE,
)
_PUNCT = re.compile(r"[^a-z0-9 ]")
_SPACES = re.compile(r"\s+")


def _normalize(name: str) -> str:
    name = name.lower()
    name = _PUNCT.sub(" ", name)
    name = _SUFFIXES.sub(" ", name)
    name = _SPACES.sub(" ", name).strip()
    return name


def fetch_universe(cfg: dict = None, force: bool = False) -> pd.DataFrame:
    cfg = cfg or load_config()
    ucfg = cfg["universe"]
    path = ROOT / ucfg["cache_path"]

    if not force and is_fresh(path, ucfg["cache_days"]):
        log.info("Using cached NSE universe: %s", path)
        return pd.read_csv(path)

    log.info("Fetching fresh NSE equity master list")
    session = nse_session()
    resp = session.get(ucfg["nse_list_url"], timeout=30)
    resp.raise_for_status()
    df = pd.read_csv(StringIO(resp.text))
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns={"SYMBOL": "symbol", "NAME OF COMPANY": "company_name", "SERIES": "series"})
    df = df[df["series"].str.strip() == "EQ"].copy()
    df["symbol"] = df["symbol"].str.strip()
    df["company_name"] = df["company_name"].str.strip()
    df["match_key"] = df["company_name"].apply(_normalize)
    df["yf_ticker"] = df["symbol"] + ".NS"

    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    log.info("Cached %d NSE equities to %s", len(df), path)
    return df


class TickerMatcher:
    """Matches free-text news headlines/body against the NSE universe by
    company name and ticker symbol mention."""

    def __init__(self, universe: pd.DataFrame):
        self.universe = universe
        self._by_match_key = {row.match_key: row.symbol for row in universe.itertuples() if row.match_key}
        self._symbols = set(universe["symbol"])
        # sort longest-first so multi-word names match before short substrings
        self._name_keys_sorted = sorted(self._by_match_key.keys(), key=len, reverse=True)

    def match(self, text: str) -> set:
        """Returns the set of ticker symbols mentioned in `text`."""
        found = set()
        norm = _normalize(text)
        upper_tokens = set(re.findall(r"\b[A-Z]{2,15}\b", text))
        found |= (upper_tokens & self._symbols)

        for key in self._name_keys_sorted:
            if len(key) < 4:
                continue
            if key in norm:
                found.add(self._by_match_key[key])
        return found


def build_matcher(cfg: dict = None) -> TickerMatcher:
    return TickerMatcher(fetch_universe(cfg))


if __name__ == "__main__":
    u = fetch_universe(force=True)
    print(u.head())
    print(f"Total NSE equities: {len(u)}")
