"""Simulates the daily scoring pipeline over historical data and reports how it
would actually have performed -- this is what lets you decide whether to trust
the live picks before risking real money. Also writes a per-day feature/label
dataset (backtest/feature_history.csv) that train_model.py trains the ML
ensemble on, so the ML model and the backtest report are built from the same
ground truth, not two diverging pipelines.
"""
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import yfinance as yf

from backtest.flows_history import fetch_historical_bulk_block
from backtest.gdelt_history import articles_by_day
from backtest.news_cache import fetch_historical_articles_cached
from backtest.ohlc_cache import get_ohlc_incremental
from common.utils import ROOT, get_logger, load_config
from data.nse_universe import build_matcher, fetch_universe
from signals.flows import bulk_block_scores
from signals.sentiment import score_text
from signals.timeseries import fitted_forecast_series

log = get_logger(__name__)


def _vectorized_technical_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Same formula as signals/technical.score_ticker, but computed as aligned
    time series in one vectorized pass instead of per-day recomputation."""
    close = df["close"].astype(float)
    volume = df["volume"].astype(float) if "volume" in df.columns else pd.Series(0, index=df.index)

    mom_1 = close / close.shift(1) - 1
    mom_5 = close / close.shift(5) - 1
    mom_10 = close / close.shift(10) - 1
    mom_20 = close / close.shift(20) - 1
    returns = close.pct_change()
    volatility_20 = returns.rolling(20).std().fillna(0)
    roll_mean_20 = close.rolling(20).mean()
    roll_std_20 = close.rolling(20).std()
    zscore_20 = ((close - roll_mean_20) / roll_std_20.replace(0, np.nan)).fillna(0)

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = (100 - 100 / (1 + rs)).fillna(50)
    rsi_component = ((rsi - 50) / 50).clip(-1, 1)
    rsi_component = rsi_component.where(rsi <= 75, rsi_component * 0.3)

    avg_vol_20 = volume.rolling(20).mean()
    vol_ratio = (volume / avg_vol_20.replace(0, np.nan)).fillna(1.0)
    vol_spike = ((vol_ratio - 1) / 3).clip(-0.5, 1.0)

    ar_forecast = fitted_forecast_series(close)  # one AR fit per ticker, aligned in-sample forecast series
    ar_component = np.tanh(ar_forecast * 10)

    technical_score = (
        0.40 * np.tanh(mom_20 * 4) + 0.20 * np.tanh(mom_5 * 6) + 0.20 * rsi_component
        + 0.10 * vol_spike + 0.10 * ar_component
    ).clip(-1, 1)

    return pd.DataFrame(
        {
            "close": close,
            "volume": volume,
            "avg_volume_20": avg_vol_20,
            "mom_1d": mom_1,
            "mom_5d": mom_5,
            "mom_10d": mom_10,
            "mom_20d": mom_20,
            "rsi": rsi,
            "volume_ratio": vol_ratio,
            "volatility_20d": volatility_20,
            "zscore_20d": zscore_20,
            "ar_forecast_return": ar_forecast,
            "technical_score": technical_score,
        }
    )


def run_backtest(cfg: dict = None) -> dict:
    cfg = cfg or load_config()
    bcfg = cfg["backtest"]
    scfg = cfg["scoring"]

    universe = fetch_universe(cfg)
    matcher = build_matcher(cfg)

    warmup_days = 30
    lookback_days = bcfg["lookback_months"] * 30
    total_days = lookback_days + warmup_days
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=total_days)

    # Rank by recent dollar volume via a quick liquidity pre-pass so the
    # backtest universe favors names actually tradeable in size.
    log.info("Selecting top %d liquid tickers for backtest universe", bcfg["universe_limit"])
    probe = yf.download(
        [s + ".NS" for s in universe["symbol"].head(400).tolist()],
        period="30d", group_by="ticker", progress=False, threads=True, auto_adjust=True,
    )
    liquidity = {}
    for sym in universe["symbol"].head(400).tolist():
        yft = sym + ".NS"
        try:
            d = probe[yft] if len(probe.columns.levels[0]) > 1 else probe
            liquidity[sym] = float((d["Close"] * d["Volume"]).tail(20).mean())
        except Exception:
            continue
    top_symbols = sorted(liquidity, key=liquidity.get, reverse=True)[: bcfg["universe_limit"]]

    log.info("Fetching %d days of OHLCV for %d tickers (incremental -- only new days actually hit the network)", total_days, len(top_symbols))
    ohlc_by_symbol = get_ohlc_incremental(top_symbols, start, end)

    tech_by_symbol = {}
    for sym, d in ohlc_by_symbol.items():
        d = d.dropna(how="all")
        if len(d) < 25:
            continue
        tech_by_symbol[sym] = _vectorized_technical_scores(d)
    log.info("Technical history computed for %d tickers", len(tech_by_symbol))

    log.info("Fetching historical news for sentiment backtest (cache-backed -- only new days hit GDELT)")
    articles = fetch_historical_articles_cached(cfg, start, end)
    news_by_day = articles_by_day(articles)

    log.info("Fetching historical bulk/block deals")
    deals_hist = fetch_historical_bulk_block(start.date(), end.date())
    deals_by_day = {d: g for d, g in deals_hist.groupby("date")} if not deals_hist.empty else {}

    all_dates = sorted(set().union(*[d.index.date for d in tech_by_symbol.values()]))
    sim_dates = [d for d in all_dates if d >= (start + timedelta(days=warmup_days)).date()]

    weights = scfg["weights"]
    feature_rows = []

    # Precompute per-day-per-ticker average sentiment once, so trend (today
    # vs the preceding few days) is a cheap dict lookup instead of
    # rescanning articles inside the sim loop.
    sentiment_by_day = {}
    for day, day_articles in news_by_day.items():
        day_scores = {}
        for a in day_articles:
            for t in matcher.match(a.text):
                day_scores.setdefault(t, []).append(score_text(a.text))
        sentiment_by_day[day] = {t: sum(v) / len(v) for t, v in day_scores.items()}

    all_news_days = sorted(sentiment_by_day.keys())

    for day in sim_dates:
        day_sentiment = sentiment_by_day.get(day, {})

        day_deals = deals_by_day.get(day)
        day_deal_scores = bulk_block_scores(day_deals) if day_deals is not None else {}

        prior_days = [d for d in all_news_days if d < day][-3:]  # trailing 3 news-days before today

        for sym, series in tech_by_symbol.items():
            if pd.Timestamp(day) not in series.index:
                continue
            row = series.loc[pd.Timestamp(day)]
            if pd.isna(row["technical_score"]) or row["close"] < scfg["min_price"] or row["avg_volume_20"] < scfg["min_avg_volume"]:
                continue

            sentiment_score = day_sentiment.get(sym, 0.0)
            prior_vals = [sentiment_by_day[d][sym] for d in prior_days if sym in sentiment_by_day.get(d, {})]
            sentiment_trend = (sentiment_score - sum(prior_vals) / len(prior_vals)) if prior_vals and sym in day_sentiment else 0.0
            deal_score = day_deal_scores.get(sym, 0.0)
            composite = (
                weights["technical"] * row["technical_score"]
                + weights["sentiment"] * sentiment_score
                + weights.get("sentiment_trend", 0.0) * sentiment_trend
                + weights["bulk_block_deals"] * deal_score
            )

            fwd = {}
            idx = series.index.get_loc(pd.Timestamp(day))
            for fd in cfg["backtest"]["forward_days"]:
                if idx + fd < len(series):
                    fwd[f"fwd_{fd}d_return"] = float(series["close"].iloc[idx + fd] / row["close"] - 1)
                else:
                    fwd[f"fwd_{fd}d_return"] = np.nan

            feature_rows.append(
                {
                    "date": day, "symbol": sym, "composite_score": composite,
                    "technical_score": row["technical_score"], "sentiment_score": sentiment_score,
                    "sentiment_trend": sentiment_trend,
                    "bulk_block_score": deal_score,
                    "mom_1d": row["mom_1d"], "mom_5d": row["mom_5d"], "mom_10d": row["mom_10d"], "mom_20d": row["mom_20d"],
                    "rsi": row["rsi"], "volume_ratio": row["volume_ratio"],
                    "volatility_20d": row["volatility_20d"], "zscore_20d": row["zscore_20d"],
                    "ar_forecast_return": row["ar_forecast_return"],
                    **fwd,
                }
            )

    feat_df = pd.DataFrame(feature_rows)
    feat_path = ROOT / "backtest" / "feature_history.csv"
    feat_df.to_csv(feat_path, index=False)
    log.info("Wrote %d feature rows to %s", len(feat_df), feat_path)

    return {"feature_df": feat_df, "report": _build_report(feat_df, cfg)}


def _build_report(feat_df: pd.DataFrame, cfg: dict) -> dict:
    if feat_df.empty:
        return {"error": "No feature rows produced -- check data fetch logs above."}

    top_n = cfg["scoring"]["top_n"]
    report_lines = []
    label = "fwd_5d_return"
    per_day_hits, per_day_avg = [], []

    for day, group in feat_df.groupby("date"):
        top = group.sort_values("composite_score", ascending=False).head(top_n)
        top = top.dropna(subset=[label])
        if top.empty:
            continue
        per_day_avg.append(top[label].mean())
        per_day_hits.append((top[label] > 0).mean())

    if not per_day_avg:
        return {"error": "No days had complete forward-return data yet (too close to today)."}

    avg_return = float(np.mean(per_day_avg))
    hit_rate = float(np.mean(per_day_hits))

    # per_day_avg holds *overlapping* 5-day forward returns (one entry per
    # trading day). Naively cumprod-ing that overstates compounded return by
    # ~5x since each 5-day move gets counted on every day inside its window.
    # For the compounding-based metrics (Sharpe/drawdown/cumulative return),
    # only use non-overlapping windows -- every 5th simulated day -- so each
    # period is independent and the compounding is actually achievable.
    forward_days = max(cfg["backtest"]["forward_days"])
    non_overlapping = np.array(per_day_avg[::forward_days])
    sharpe_like = float(non_overlapping.mean() / non_overlapping.std()) if non_overlapping.std() > 0 else 0.0
    cum = np.cumprod(1 + non_overlapping)
    max_drawdown = float(np.min(cum / np.maximum.accumulate(cum) - 1)) if len(cum) else 0.0

    report = {
        "trading_days_simulated": len(per_day_avg),
        "avg_top_n_forward_5d_return": avg_return,
        "hit_rate": hit_rate,
        "non_overlapping_periods": len(non_overlapping),
        "sharpe_like_ratio": sharpe_like,
        "max_drawdown": max_drawdown,
        "final_cumulative_return": float(cum[-1] - 1) if len(cum) else 0.0,
    }
    log.info("Backtest report: %s", report)
    return report


if __name__ == "__main__":
    result = run_backtest()
    print(result["report"])
