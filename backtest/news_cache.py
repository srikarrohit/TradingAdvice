"""Day-level cache for GDELT historical articles: each retrain only fetches
days it doesn't already have cached, instead of re-querying GDELT's rate-
limited API for the same ~90-day retention window every single run."""
import json
from datetime import date, datetime, timedelta, timezone

from backtest.gdelt_history import GDELT_DOC_API_RETENTION_DAYS
from common.utils import ROOT, get_logger
from data.news_fetch import Article, fetch_gdelt

log = get_logger(__name__)

CACHE_PATH = ROOT / "data_cache" / "gdelt_news_cache.json"


def _load_cache() -> dict:
    if not CACHE_PATH.exists():
        return {}
    try:
        raw = json.loads(CACHE_PATH.read_text())
    except json.JSONDecodeError:
        return {}
    cache = {}
    for day_str, articles in raw.items():
        cache[day_str] = [
            Article(
                source=a["source"], title=a["title"], summary=a.get("summary", ""),
                published=datetime.fromisoformat(a["published"]), url=a.get("url", ""),
            )
            for a in articles
        ]
    return cache


def _save_cache(cache: dict) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    serializable = {
        day_str: [
            {"source": a.source, "title": a.title, "summary": a.summary, "published": a.published.isoformat(), "url": a.url}
            for a in articles
        ]
        for day_str, articles in cache.items()
    }
    CACHE_PATH.write_text(json.dumps(serializable))


def fetch_historical_articles_cached(cfg: dict, start: datetime, end: datetime) -> list:
    retention_cutoff = datetime.now(timezone.utc) - timedelta(days=GDELT_DOC_API_RETENTION_DAYS)
    effective_start = max(start, retention_cutoff)
    if effective_start >= end:
        log.warning("Backtest window starts before GDELT retention (~%dd) -- sentiment neutral before %s",
                    GDELT_DOC_API_RETENTION_DAYS, effective_start.date())
        return []

    cache = _load_cache()
    needed_days = []
    d = effective_start.date()
    while d < end.date():
        needed_days.append(d)
        d += timedelta(days=1)

    missing_days = [d for d in needed_days if d.isoformat() not in cache]
    if missing_days:
        log.info("GDELT cache: %d/%d days already cached, fetching %d new days", len(needed_days) - len(missing_days), len(needed_days), len(missing_days))
        fetched_by_day = {}
        cursor_idx = 0
        chunk_days = 3
        while cursor_idx < len(missing_days):
            chunk = missing_days[cursor_idx: cursor_idx + chunk_days]
            chunk_start = datetime.combine(chunk[0], datetime.min.time(), tzinfo=timezone.utc)
            chunk_end = datetime.combine(chunk[-1] + timedelta(days=1), datetime.min.time(), tzinfo=timezone.utc)
            articles = fetch_gdelt(cfg, start=chunk_start, end=chunk_end)
            for a in articles:
                fetched_by_day.setdefault(a.published.date().isoformat(), []).append(a)
            cursor_idx += chunk_days

        for d in missing_days:
            cache[d.isoformat()] = fetched_by_day.get(d.isoformat(), [])  # cache the miss too -- an empty day stays empty, not re-fetched forever
        _save_cache(cache)
    else:
        log.info("GDELT cache: all %d needed days already cached, no fetch needed", len(needed_days))

    all_articles = []
    for d in needed_days:
        all_articles.extend(cache.get(d.isoformat(), []))
    log.info("GDELT historical: %d articles from %s to %s (cache-backed)", len(all_articles), effective_start.date(), end.date())
    return all_articles
