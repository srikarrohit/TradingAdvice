"""Pulls broad market news once (not per-ticker) from free RSS feeds and GDELT,
so attribution to tickers happens downstream via TickerMatcher against the full text."""
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import feedparser
import requests

from common.utils import get_logger, load_config

log = get_logger(__name__)


@dataclass
class Article:
    source: str
    title: str
    summary: str
    published: datetime
    url: str = ""

    @property
    def text(self) -> str:
        return f"{self.title}. {self.summary}"


def _parse_rss_time(entry) -> datetime:
    for key in ("published_parsed", "updated_parsed"):
        t = getattr(entry, key, None)
        if t:
            return datetime(*t[:6], tzinfo=timezone.utc)
    return datetime.now(timezone.utc)


def fetch_rss(cfg: dict = None) -> list:
    cfg = cfg or load_config()
    ncfg = cfg["news"]
    cutoff = datetime.now(timezone.utc) - timedelta(hours=ncfg["lookback_hours"])
    articles = []

    for feed in ncfg["rss_feeds"]:
        try:
            parsed = feedparser.parse(feed["url"])
            if parsed.bozo and not parsed.entries:
                raise parsed.bozo_exception
            count = 0
            for entry in parsed.entries:
                published = _parse_rss_time(entry)
                if published < cutoff:
                    continue
                articles.append(
                    Article(
                        source=feed["name"],
                        title=getattr(entry, "title", ""),
                        summary=getattr(entry, "summary", ""),
                        published=published,
                        url=getattr(entry, "link", ""),
                    )
                )
                count += 1
            log.info("RSS %s: %d recent articles", feed["name"], count)
        except Exception as e:
            log.warning("RSS feed %s failed, skipping: %s", feed["name"], e)

    return articles


def fetch_gdelt(cfg: dict = None, start: datetime = None, end: datetime = None) -> list:
    """Uses GDELT's DOC 2.0 API (simple date-ranged search) rather than raw GKG
    dumps -- far lighter to fetch/parse and sufficient for headline-level sentiment."""
    cfg = cfg or load_config()
    gcfg = cfg["news"]["gdelt"]
    if not gcfg.get("enabled", True):
        return []

    end = end or datetime.now(timezone.utc)
    start = start or (end - timedelta(hours=cfg["news"]["lookback_hours"]))

    params = {
        "query": gcfg["query"],
        "mode": "artlist",
        "format": "json",
        "maxrecords": 250,
        "sort": "datedesc",
        "startdatetime": start.strftime("%Y%m%d%H%M%S"),
        "enddatetime": end.strftime("%Y%m%d%H%M%S"),
    }
    articles = []
    try:
        resp = requests.get(gcfg["doc_api"], params=params, timeout=20)
        resp.raise_for_status()
        data = resp.json()
        for item in data.get("articles", []):
            try:
                published = datetime.strptime(item["seendate"], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
            except (KeyError, ValueError):
                published = datetime.now(timezone.utc)
            articles.append(
                Article(
                    source="gdelt:" + item.get("domain", ""),
                    title=item.get("title", ""),
                    summary="",
                    published=published,
                    url=item.get("url", ""),
                )
            )
        log.info("GDELT: %d articles", len(articles))
    except Exception as e:
        log.warning("GDELT fetch failed, skipping: %s", e)

    return articles


def fetch_all(cfg: dict = None) -> list:
    cfg = cfg or load_config()
    return fetch_rss(cfg) + fetch_gdelt(cfg)


if __name__ == "__main__":
    arts = fetch_all()
    print(f"Fetched {len(arts)} articles")
    for a in arts[:5]:
        print(a.source, "|", a.title)
