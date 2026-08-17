"""Shared once-a-day technical baseline (is_liquid, volume_ratio, volatility_20d,
etc.) used by the standalone rolling signals (momentum-shift, scalp) that run
every few minutes from market open onward. Rebuilding this from a full
~2080-ticker OHLC fetch on every firing would blow their cadence for no
benefit -- it barely moves intraday -- so it's built once per day and cached,
shared across whichever of these scripts asks for it first."""
import json

from common.utils import ROOT, get_logger, load_config
from data.nse_universe import fetch_universe
from data.price_fetch import get_price_source
from signals.technical import score_all as score_technical

log = get_logger(__name__)

CACHE_DIR = ROOT / "data_cache"


def get_or_build_technical_baseline(cfg: dict, today_str: str) -> dict:
    cache_path = CACHE_DIR / f"technical_baseline_{today_str}.json"
    if cache_path.exists():
        try:
            with open(cache_path, "r") as f:
                log.info("Loaded cached technical baseline (%s)", cache_path.name)
                return json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            log.warning("Baseline cache unreadable (%s), rebuilding: %s", cache_path.name, e)

    cfg = cfg or load_config()
    universe = fetch_universe(cfg)
    symbols = universe["symbol"].tolist()
    log.info("Building today's technical baseline: OHLC for %d tickers", len(symbols))
    price_source = get_price_source(cfg)
    ohlc = price_source.get_ohlc(symbols, days=cfg["price"]["history_days"])
    technical = score_technical(ohlc, cfg["scoring"]["min_price"], cfg["scoring"]["min_avg_volume"])

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(".json.tmp")
    with open(tmp_path, "w") as f:
        json.dump(technical, f)
    tmp_path.replace(cache_path)  # atomic swap, avoids a partial read if another script races in
    # today's baseline is the only one worth keeping; clear stale prior days
    for stale in CACHE_DIR.glob("technical_baseline_*.json"):
        if stale.name != cache_path.name:
            stale.unlink(missing_ok=True)
    return technical
