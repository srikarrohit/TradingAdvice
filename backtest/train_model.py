"""Trains an ensemble ML model (Random Forest + Gradient Boosting + Ridge,
combined via VotingRegressor) on the feature/label history that backtest.py
produces, to predict forward 5-day return per ticker. This is layered on top
of the rule-based composite score, not a replacement -- see signals/ml_model.py
for how the two are blended in the live daily run.

Time-based (not random) train/test split: models are trained only on the
earlier portion of history and evaluated on the later portion, since a random
split would leak future information into training and produce misleadingly
good backtest numbers.
"""
import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, VotingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from common.utils import ROOT, get_logger, load_config

log = get_logger(__name__)

FEATURES = [
    "technical_score", "sentiment_score", "sentiment_trend", "bulk_block_score",
    "mom_1d", "mom_5d", "mom_10d", "mom_20d", "rsi", "volume_ratio",
    "volatility_20d", "zscore_20d", "ar_forecast_return",
]


def _build_ensemble() -> VotingRegressor:
    rf = RandomForestRegressor(n_estimators=200, max_depth=6, min_samples_leaf=10, n_jobs=-1, random_state=42)
    gb = GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.05, random_state=42)
    ridge = Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=1.0))])
    return VotingRegressor([("rf", rf), ("gb", gb), ("ridge", ridge)])


def train(cfg: dict = None) -> dict:
    cfg = cfg or load_config()
    mlcfg = cfg["ml"]
    label = mlcfg["label"]

    feat_path = ROOT / "backtest" / "feature_history.csv"
    if not feat_path.exists():
        raise FileNotFoundError(f"{feat_path} not found -- run backtest/backtest.py first to generate it.")

    df = pd.read_csv(feat_path, parse_dates=["date"]).dropna(subset=FEATURES + [label])
    if len(df) < mlcfg["min_training_rows"]:
        raise ValueError(f"Only {len(df)} usable rows (< {mlcfg['min_training_rows']} minimum) -- widen the backtest lookback window first.")

    df = df.sort_values("date")
    split_idx = int(len(df) * 0.8)
    split_date = df["date"].iloc[split_idx]
    train_df, test_df = df[df["date"] < split_date], df[df["date"] >= split_date]
    log.info("Train: %d rows (< %s), Test: %d rows (>= %s)", len(train_df), split_date.date(), len(test_df), split_date.date())

    model = _build_ensemble()
    model.fit(train_df[FEATURES], train_df[label])

    test_pred = model.predict(test_df[FEATURES])
    rank_corr, _ = spearmanr(test_pred, test_df[label])

    top_n = cfg["scoring"]["top_n"]
    hits = []
    for day, group in test_df.assign(pred=test_pred).groupby("date"):
        top = group.sort_values("pred", ascending=False).head(top_n)
        if not top.empty:
            hits.append((top[label] > 0).mean())
    ml_hit_rate = float(np.mean(hits)) if hits else float("nan")

    metrics = {
        "train_rows": len(train_df), "test_rows": len(test_df),
        "test_rank_correlation": float(rank_corr), "test_top_n_hit_rate": ml_hit_rate,
    }
    log.info("ML model test metrics: %s", metrics)

    # Refit on the full dataset for the deployed model (test split was only for evaluation).
    final_model = _build_ensemble()
    final_model.fit(df[FEATURES], df[label])

    model_path = ROOT / mlcfg["model_path"]
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final_model, "features": FEATURES, "metrics": metrics}, model_path)
    log.info("Saved ML ensemble to %s", model_path)

    _append_training_history(metrics)
    return metrics


def _append_training_history(metrics: dict) -> None:
    """Appends this run's metrics to a running log so the dashboard can chart
    how the model evolves across retraining runs (hourly, via the scheduled
    train_and_sync task)."""
    import pandas as pd

    history_path = ROOT / "data_cache" / "ml_training_history.csv"
    history_path.parent.mkdir(parents=True, exist_ok=True)
    row = pd.DataFrame([{"timestamp": pd.Timestamp.now().isoformat(), **metrics}])
    if history_path.exists():
        row.to_csv(history_path, mode="a", header=False, index=False)
    else:
        row.to_csv(history_path, index=False)


if __name__ == "__main__":
    print(train())
