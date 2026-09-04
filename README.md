# India Daily Stock Screener

Scans free/open news + market data across NSE-listed equities every morning and
produces a ranked "buy candidate" list, combining a transparent rule-based
composite score with an ML ensemble trained on historical backtest data.

## ⚠️ Disclaimer

This is a research/screening tool, **not investment advice**. News-sentiment
and technical screens are weak-to-moderate predictors on their own. Check
`backtest/` results before trusting the daily output with real capital.
Nothing here places trades automatically.

## Architecture

**Mid-migration from an all-Python stack to Python-for-training +
Rust-for-everything-else.** The original implementation (data fetching,
signals, dashboard, notifications) has moved to `archive/` as reference
material; `rust/` holds the in-progress Rust port that will become the live
API/business-logic layer. See `archive/README.md` for why, and the Rust
crates' doc comments for per-module porting status (all stubs as of this
writing — nothing in `rust/` is live yet). `backtest/` is unaffected by this
move and remains the only active Python code.

- **Universe**: all NSE-listed equities (`archive/data/nse_universe.py`),
  ~1,900 stocks.
- **News**: RSS feeds + GDELT, fetched broadly once and matched to tickers by
  company name (not per-ticker queries) — `archive/data/news_fetch.py`.
- **Prices**: `archive/data/price_fetch.py` — yfinance by default; a Kite
  Connect adapter is included and switches on automatically once you
  configure it (see below).
- **Signals**: technical momentum/RSI/volatility
  (`archive/signals/technical.py`), finance-lexicon sentiment
  (`archive/signals/sentiment.py`), institutional bulk/block-deal + FII/DII
  flow (`archive/signals/flows.py`).
- **Scoring**: `archive/signals/scoring.py` blends the rule-based composite
  with the ML ensemble (`archive/signals/ml_model.py`) if a trained model is
  present.
- **Backtest + ML training** (active Python, `backtest/`): `backtest/backtest.py`
  simulates the pipeline over history and reports hit rate / avg return /
  Sharpe / drawdown vs the Nifty 500. `backtest/train_model.py` trains a
  Random Forest + Gradient Boosting + Ridge ensemble on that same historical
  data to predict forward 5-day return. It still imports from `archive/data`
  and `archive/signals` (via a transitional `sys.path` shim in
  `common/utils.py`) to build its feature history — see `archive/README.md`.

## Split deployment

- **Local machine**: run backtests and (re)train the ML model here — this is
  RAM-heavy and not time-sensitive.
- **EC2 (16.112.243.119, Elastic IP, t3.micro)**: runs only the lightweight daily
  inference job (`archive/run_daily.py` today; will become a Rust binary) on a
  cron schedule shortly after NSE open. It uses whatever trained model you've
  synced over; if none is present it runs on the rule-based composite alone.

## Setup

```
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # Linux (EC2)
pip install -r requirements.txt
```

## Usage

```
python archive/run_daily.py          # today's ranked picks -> output/YYYY-MM-DD_picks.csv
python -m backtest.backtest          # run the historical simulation -> backtest/feature_history.csv
python -m backtest.train_model       # train the ML ensemble from that feature history
```

## Kite Connect (optional, for live data)

1. Register an app at https://kite.trade — Redirect URL can be `https://127.0.0.1`
   (Kite requires HTTPS but nothing needs to actually be listening there; the
   auto-login script reads the token straight out of the redirect URL).
2. Set these environment variables (never commit them):
   - `KITE_API_KEY`, `KITE_API_SECRET` — from the app you registered
   - `KITE_USER_ID`, `KITE_PASSWORD`, `KITE_TOTP_SECRET` — needed only for
     fully automated daily token refresh (`data/kite_auth.py`). `KITE_TOTP_SECRET`
     is the base32 secret from when you set up 2FA, not a one-time code.
3. Set `kite.enabled: true` in `config.yaml`.

Without the login/TOTP vars, `price_fetch.py` falls back to yfinance
automatically — the pipeline always runs, live data is a drop-in upgrade
whenever it's configured.

## Known limitations (free-data honesty)

- NSE/GDELT/RSS endpoints can change without notice; fetchers are written to
  skip a failed source rather than abort the whole run — check logs if a
  day's picks look thin.
- GDELT's DOC API only covers ~3 months of full-text search, so the
  backtest's sentiment component has no coverage before that — technical and
  flow components still backtest over the full configured window.
- Backtesting runs over the top ~200 most liquid names (`backtest.universe_limit`
  in `config.yaml`) for tractability; the live daily run still scores the full
  NSE universe.
