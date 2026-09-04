"""Finance-domain sentiment scoring. Uses a compact lexicon of finance-specific
positive/negative/uncertainty terms (categories inspired by the Loughran-McDonald
financial dictionary) embedded directly rather than fetched, since there's no
single stable free direct-download URL for the official LM word list. Swap in
the full official dictionary (sraf.nd.edu) later by loading it into these sets
if you want finer-grained coverage -- the scoring function doesn't need to change.
"""
import re
from collections import defaultdict

from data.news_fetch import Article

POSITIVE = {
    "beat", "beats", "beating", "surge", "surged", "surges", "rally", "rallied", "rallies",
    "growth", "grew", "growing", "profit", "profits", "profitable", "gain", "gains", "gained",
    "upgrade", "upgraded", "outperform", "bullish", "record", "strong", "stronger", "strength",
    "expansion", "expand", "expanded", "boost", "boosted", "improve", "improved", "improvement",
    "positive", "robust", "milestone", "win", "wins", "won", "award", "awarded", "order",
    "orders", "contract", "deal", "partnership", "buyback", "dividend", "bonus", "jump", "jumped",
    "soar", "soared", "soars", "recovery", "recovered", "exceed", "exceeded", "exceeds",
    "highest", "top", "success", "successful", "acquire", "acquisition", "innovative",
    "breakthrough", "raised", "raise", "hike", "hiked", "optimistic", "opportunity", "leader",
    "leading", "outstanding", "efficient", "efficiency", "accretive",
}

NEGATIVE = {
    "miss", "missed", "misses", "plunge", "plunged", "plunges", "fall", "fell", "falling",
    "falls", "loss", "losses", "decline", "declined", "declines", "downgrade", "downgraded",
    "bearish", "weak", "weaker", "weakness", "slump", "slumped", "slowdown", "cut", "cuts",
    "layoff", "layoffs", "fraud", "scam", "probe", "investigation", "lawsuit", "penalty",
    "penalized", "fine", "fined", "default", "defaulted", "bankruptcy", "insolvency", "crash",
    "crashed", "crisis", "concern", "concerns", "risk", "risks", "risky", "warning", "warns",
    "warned", "negative", "underperform", "recall", "recalled", "suspend", "suspended",
    "resign", "resigned", "resignation", "scandal", "debt", "delay", "delayed", "delays",
    "shortfall", "worst", "lowest", "drop", "dropped", "drops", "tumble", "tumbled",
    "sell-off", "selloff", "volatile", "volatility", "uncertain", "uncertainty", "litigation",
    "strike", "shutdown", "closure", "job cuts", "loss-making",
}

_WORD_RE = re.compile(r"[a-z']+")


def score_text(text: str) -> float:
    """Returns a score in roughly [-1, 1]: (pos-neg)/(pos+neg), 0 if no hits."""
    words = _WORD_RE.findall(text.lower())
    pos = sum(1 for w in words if w in POSITIVE)
    neg = sum(1 for w in words if w in NEGATIVE)
    total = pos + neg
    if total == 0:
        return 0.0
    return (pos - neg) / total


def score_by_ticker(articles: list, matcher, trend_cutoff_hours: float = 6.0) -> dict:
    """Aggregates sentiment per ticker across all matched articles, weighting by
    recency (more recent articles count more) and article count (more coverage
    = more confident signal, dampened by sqrt to avoid one noisy source dominating).

    Also computes sentiment_trend: live/fresh news (within trend_cutoff_hours)
    vs the rest of the lookback window, so a ticker whose coverage just turned
    negative reads differently from one that's been steadily negative all
    along, even if their average sentiment_score looks the same."""
    from datetime import datetime, timezone
    import math

    now = datetime.now(timezone.utc)
    per_ticker_scores = defaultdict(list)
    per_ticker_articles = defaultdict(list)
    per_ticker_recent_raw = defaultdict(list)
    per_ticker_older_raw = defaultdict(list)

    for article in articles:
        tickers = matcher.match(article.text)
        if not tickers:
            continue
        s = score_text(article.text)
        age_hours = max(0.0, (now - article.published).total_seconds() / 3600)
        recency_weight = max(0.1, 1.0 - age_hours / 48.0)
        for t in tickers:
            per_ticker_scores[t].append(s * recency_weight)
            per_ticker_articles[t].append(article)
            (per_ticker_recent_raw[t] if age_hours <= trend_cutoff_hours else per_ticker_older_raw[t]).append(s)

    result = {}
    for ticker, scores in per_ticker_scores.items():
        avg = sum(scores) / len(scores)
        confidence = min(1.0, math.sqrt(len(scores)) / 3.0)

        recent, older = per_ticker_recent_raw.get(ticker), per_ticker_older_raw.get(ticker)
        if recent and older:
            trend = (sum(recent) / len(recent)) - (sum(older) / len(older))
        else:
            trend = 0.0  # not enough of a before/after split to call it a trend

        result[ticker] = {
            "sentiment_score": avg * confidence,
            "sentiment_trend": trend,
            "article_count": len(scores),
            "headlines": [a.title for a in per_ticker_articles[ticker][:5]],
        }
    return result
