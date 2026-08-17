"""Loads the trained ML ensemble (backtest/train_model.py) and scores today's
tickers. Returns an empty dict gracefully if no model has been trained yet --
run_daily.py works fine on the rule-based composite alone until then."""
import numpy as np
import pandas as pd

from common.utils import ROOT, get_logger, load_config

log = get_logger(__name__)

_ML_SCALE = 0.03  # maps a predicted +-3% forward return to roughly +-1, consistent with the other score components


def load_model(cfg: dict = None):
    cfg = cfg or load_config()
    model_path = ROOT / cfg["ml"]["model_path"]
    if not model_path.exists():
        return None
    try:
        import joblib
        return joblib.load(model_path)
    except Exception as e:
        log.warning("Failed to load ML model, skipping ML component: %s", e)
        return None


def score_all(technical: dict, sentiment: dict, deal_scores: dict, bundle: dict) -> dict:
    """technical/sentiment/deal_scores keyed by symbol, matching the columns
    train_model.FEATURES expects. Returns {symbol: ml_score in ~[-1,1]}."""
    if bundle is None:
        return {}

    model, features = bundle["model"], bundle["features"]
    rows, symbols = [], []
    for symbol, tech in technical.items():
        sent = sentiment.get(symbol, {})
        row = {
            "technical_score": tech["technical_score"],
            "sentiment_score": sent.get("sentiment_score", 0.0),
            "sentiment_trend": sent.get("sentiment_trend", 0.0),
            "bulk_block_score": deal_scores.get(symbol, 0.0),
            "mom_1d": tech.get("mom_1d", 0.0),
            "mom_5d": tech["mom_5d"],
            "mom_10d": tech.get("mom_10d", 0.0),
            "mom_20d": tech["mom_20d"],
            "rsi": tech["rsi"],
            "volume_ratio": tech["volume_ratio"],
            "volatility_20d": tech.get("volatility_20d", 0.0),
            "zscore_20d": tech.get("zscore_20d", 0.0),
            "ar_forecast_return": tech.get("ar_forecast_return", 0.0),
        }
        rows.append(row)
        symbols.append(symbol)

    if not rows:
        return {}

    X = pd.DataFrame(rows)[features]
    try:
        preds = model.predict(X)
    except Exception as e:
        log.warning("ML prediction failed, skipping ML component: %s", e)
        return {}

    scores = np.tanh(preds / _ML_SCALE)
    return dict(zip(symbols, scores.tolist()))
