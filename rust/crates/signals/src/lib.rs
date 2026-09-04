//! Port of `archive/signals/`: scoring, technical/chart indicators,
//! sentiment, flows, portfolio, and the AR(5) timeseries forecast.
//! Stub only -- not yet implemented.
//!
//! Planned modules (see migration plan, easiest first): scoring,
//! opening_range, sentiment, flows, momentum_shift, scalp/futures/options
//! signals, chart_indicators (large but mechanical), timeseries (hand-rolled
//! closed-form OLS for the AR(5) forecast instead of statsmodels),
//! portfolio, portfolio_builder, ml_model (moves to the `ml` crate instead).

pub fn placeholder() -> &'static str {
    "signals: not yet implemented"
}
