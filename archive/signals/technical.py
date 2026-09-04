"""Momentum/RSI/volume-spike scoring from OHLCV history. Present for every
ticker regardless of news coverage, so news-less stocks still rank on this alone."""
import numpy as np
import pandas as pd

from common.utils import get_logger
from signals.timeseries import forecast_next_return

log = get_logger(__name__)


def rsi(close: pd.Series, period: int = 14) -> float:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(period).mean().iloc[-1]
    avg_loss = loss.rolling(period).mean().iloc[-1]
    if avg_loss == 0 or pd.isna(avg_loss):
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def score_ticker(df: pd.DataFrame, min_price: float, min_avg_volume: float) -> dict:
    """Returns None only if there's not enough price history to compute
    indicators -- NOT for liquidity/price reasons. This feeds the full
    scored universe used by stock search, so every NSE stock with a trading
    history is searchable. min_price/min_avg_volume are still computed as an
    `is_liquid` flag so the picks list (built downstream) can filter on it,
    but a thin/illiquid stock still gets scored and stays searchable."""
    if df is None or len(df) < 25 or "close" not in df.columns:
        return None

    close = df["close"].astype(float)
    volume = df["volume"].astype(float) if "volume" in df.columns else pd.Series(dtype=float)
    last_price = close.iloc[-1]
    avg_volume_20 = volume.tail(20).mean() if not volume.empty else 0
    is_liquid = last_price >= min_price and avg_volume_20 >= min_avg_volume

    mom_1 = close.iloc[-1] / close.iloc[-2] - 1 if len(close) > 2 else 0.0
    mom_5 = close.iloc[-1] / close.iloc[-6] - 1 if len(close) > 6 else 0.0
    mom_10 = close.iloc[-1] / close.iloc[-11] - 1 if len(close) > 11 else 0.0
    mom_20 = close.iloc[-1] / close.iloc[-21] - 1 if len(close) > 21 else 0.0
    sma_5 = float(close.tail(5).mean())
    returns = close.pct_change()
    volatility_20 = float(returns.tail(20).std()) if len(returns) > 20 else 0.0
    tail20 = close.tail(20)
    zscore_20 = float((last_price - tail20.mean()) / tail20.std()) if len(tail20) > 1 and tail20.std() > 0 else 0.0
    r = rsi(close)
    # RSI centered so 50=neutral -> 0, capped at extremes; avoid chasing already-overbought names
    rsi_component = np.clip((r - 50) / 50, -1, 1)
    if r > 75:
        rsi_component *= 0.3  # overbought: dampen rather than reward further

    vol_ratio = (volume.iloc[-1] / avg_volume_20) if avg_volume_20 > 0 else 1.0
    vol_spike_component = np.clip((vol_ratio - 1) / 3, -0.5, 1.0)

    ar_forecast = forecast_next_return(close)  # genuine autoregressive time-series model, see signals/timeseries.py
    ar_component = np.tanh(ar_forecast * 10)

    technical_score = np.clip(
        0.40 * np.tanh(mom_20 * 4) + 0.20 * np.tanh(mom_5 * 6) + 0.20 * rsi_component
        + 0.10 * vol_spike_component + 0.10 * ar_component,
        -1, 1,
    )

    return {
        "technical_score": float(technical_score),
        "last_price": float(last_price),
        "is_liquid": bool(is_liquid),
        "avg_volume_20d": float(avg_volume_20),
        "mom_1d": float(mom_1),
        "mom_5d": float(mom_5),
        "mom_10d": float(mom_10),
        "mom_20d": float(mom_20),
        "rsi": float(r),
        "volume_ratio": float(vol_ratio),
        "volatility_20d": volatility_20,
        "zscore_20d": zscore_20,
        "ar_forecast_return": float(ar_forecast),
    }


def score_all(ohlc: dict, min_price: float, min_avg_volume: float) -> dict:
    result = {}
    for symbol, df in ohlc.items():
        s = score_ticker(df, min_price, min_avg_volume)
        if s:
            result[symbol] = s
    liquid_count = sum(1 for s in result.values() if s["is_liquid"])
    log.info("Technical scores computed for %d/%d tickers (%d pass liquidity filters for picks)", len(result), len(ohlc), liquid_count)
    return result
