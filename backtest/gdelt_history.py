"""Historical sentiment for backtesting via GDELT's DOC 2.0 API.

Honest limitation: the DOC API only serves roughly the trailing 3 months of
full-text search, not multi-year history (that requires downloading raw GKG
files, which is much heavier and out of scope for a small EC2 box). So the
backtest's sentiment component only has coverage for the recent portion of
whatever lookback window you configure -- dates outside that window get a
neutral (0) sentiment score, and the backtest report calls this out explicitly
rather than silently faking coverage.
"""
from datetime import datetime, timedelta, timezone

from common.utils import get_logger, load_config
from data.news_fetch import Article, fetch_gdelt

log = get_logger(__name__)

GDELT_DOC_API_RETENTION_DAYS = 90


def fetch_historical_articles(cfg: dict, start: datetime, end: datetime) -> list:
    """Chunks the request into <=1 day windows (the DOC API caps maxrecords per
    call) and only queries the portion of [start, end] within GDELT's retention."""
    cfg = cfg or load_config()
    retention_cutoff = datetime.now(timezone.utc) - timedelta(days=GDELT_DOC_API_RETENTION_DAYS)
    effective_start = max(start, retention_cutoff)
    if effective_start >= end:
        log.warning(
            "Backtest window starts before GDELT DOC API retention (~%dd) -- "
            "sentiment will be neutral (0) before %s",
            GDELT_DOC_API_RETENTION_DAYS,
            effective_start.date(),
        )
        return []

    all_articles = []
    cursor = effective_start
    chunk = timedelta(days=3)  # coarser chunking trades some per-day precision for ~3x fewer requests
    n_chunks = 0
    while cursor < end:
        window_end = min(cursor + chunk, end)
        all_articles.extend(fetch_gdelt(cfg, start=cursor, end=window_end))
        cursor = window_end
        n_chunks += 1
        if n_chunks % 5 == 0:
            log.info("GDELT historical progress: %s / %s (%d articles so far)", cursor.date(), end.date(), len(all_articles))
    log.info("GDELT historical: %d articles from %s to %s", len(all_articles), effective_start.date(), end.date())
    return all_articles


def articles_by_day(articles: list) -> dict:
    """Buckets articles by calendar date (UTC) for per-day sentiment lookups."""
    by_day = {}
    for a in articles:
        day = a.published.date()
        by_day.setdefault(day, []).append(a)
    return by_day
