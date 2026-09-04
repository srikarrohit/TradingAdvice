//! Port of `archive/data/`: universe/news/flows/price fetchers, Kite auth
//! and WebSocket streaming. Stub only -- not yet implemented.
//!
//! Planned modules (see migration plan): nse_universe, news_fetch,
//! flows_fetch, price_fetch (yfinance has no Rust crate -- needs a
//! hand-rolled client against Yahoo's chart endpoints), kite_auth
//! (TOTP login automation), kite_stream (Kite's binary tick protocol
//! over WebSocket, no official Rust SDK).

pub fn placeholder() -> &'static str {
    "data: not yet implemented"
}
