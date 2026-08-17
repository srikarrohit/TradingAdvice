"""A genuine time-series model (autoregression on daily returns) layered in
alongside the tree-ensemble's lag-feature approach. Deliberately AR(k) via
statsmodels' AutoReg rather than full ARIMA/SARIMAX or a per-ticker deep
sequence model: returns are already stationary (no differencing needed),
AutoReg fits in milliseconds even for thousands of tickers, and daily-return
autocorrelation is weak enough that a heavier model wouldn't find more
signal -- it would just overfit noise. This is one new feature
(`ar_forecast_return`) into the same ensemble, not a separate model."""
import numpy as np
import pandas as pd
from statsmodels.tsa.ar_model import AutoReg

from common.utils import get_logger

log = get_logger(__name__)

AR_LAGS = 5
MIN_OBS = AR_LAGS + 10


def forecast_next_return(close: pd.Series) -> float:
    """Live use: fits once on all available history, returns the forecast
    for the next period's return. 0.0 if there isn't enough history or the
    fit fails (e.g. a constant/near-constant series)."""
    returns = close.pct_change().dropna()
    if len(returns) < MIN_OBS:
        return 0.0
    try:
        model = AutoReg(returns.values, lags=AR_LAGS, old_names=False).fit()
        return float(model.forecast(1)[0])
    except (ValueError, np.linalg.LinAlgError):
        return 0.0


def fitted_forecast_series(close: pd.Series) -> pd.Series:
    """Backtest use: fits once per ticker on its full history, returns the
    in-sample one-step-ahead fitted values aligned to `close`'s index (offset
    by the return calc + AR_LAGS warmup, filled with 0 before that). This is
    what makes it tractable to backtest across thousands of ticker-days
    without refitting per day."""
    returns = close.pct_change()
    valid = returns.dropna()
    if len(valid) < MIN_OBS:
        return pd.Series(0.0, index=close.index)
    try:
        model = AutoReg(valid.values, lags=AR_LAGS, old_names=False).fit()
        fitted = pd.Series(model.fittedvalues, index=valid.index[AR_LAGS:])
        return fitted.reindex(close.index, fill_value=0.0)
    except (ValueError, np.linalg.LinAlgError):
        return pd.Series(0.0, index=close.index)
