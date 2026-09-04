import logging
import sys
import time
from pathlib import Path

import requests
import yaml

ROOT = Path(__file__).resolve().parent.parent

# TRANSITIONAL: data/, signals/, notify/ moved to archive/ (Python->Rust
# migration, see archive/README.md) but backtest/ still imports from them to
# build feature_history.csv. Remove this once the Rust data/signals crates
# can export training features directly and backtest/ no longer needs the
# archived Python fetchers/scorers.
sys.path.insert(0, str(ROOT / "archive"))


def load_config(path: str = None) -> dict:
    path = path or (ROOT / "config.yaml")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


_BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
}


def nse_session() -> requests.Session:
    """NSE blocks bare script requests; warming a session against the homepage first
    picks up the cookies their APIs expect."""
    s = requests.Session()
    s.headers.update(_BROWSER_HEADERS)
    try:
        s.get("https://www.nseindia.com", timeout=10)
        time.sleep(0.5)
    except requests.RequestException:
        pass
    return s


def cache_path(relative: str) -> Path:
    p = ROOT / relative
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def is_fresh(path: Path, max_age_days: float) -> bool:
    if not path.exists():
        return False
    age_seconds = time.time() - path.stat().st_mtime
    return age_seconds < max_age_days * 86400
