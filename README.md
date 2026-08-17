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

- **Universe**: all NSE-listed equities (`data/nse_universe.py`), ~1,900 stocks.
- **News**: RSS feeds + GDELT, fetched broadly once and matched to tickers by
  company name (not per-ticker queries) — `data/news_fetch.py`.
- **Prices**: `data/price_fetch.py` — yfinance by default; a Kite Connect
  adapter is included and switches on automatically once you configure it
  (see below).
- **Signals**: technical momentum/RSI/volatility (`signals/technical.py`),
  finance-lexicon sentiment (`signals/sentiment.py`), institutional
  bulk/block-deal + FII/DII flow (`signals/flows.py`).
- **Scoring**: `signals/scoring.py` blends the rule-based composite with the
  ML ensemble (`signals/ml_model.py`) if a trained model is present.
- **Backtest + ML training**: `backtest/backtest.py` simulates the pipeline
  over history and reports hit rate / avg return / Sharpe / drawdown vs the
  Nifty 500. `backtest/train_model.py` trains a Random Forest + Gradient
  Boosting + Ridge ensemble on that same historical data to predict forward
  5-day return.

## Split deployment

- **Local machine**: run backtests and (re)train the ML model here — this is
  RAM-heavy and not time-sensitive.
- **EC2 (18.61.57.195)**: runs only the lightweight daily inference job
  (`run_daily.py`) on a cron schedule shortly after NSE open. It uses whatever
  trained model you've synced over; if none is present it runs on the
  rule-based composite alone.

## Setup

```
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # Linux (EC2)
pip install -r requirements.txt
```

## Usage

```
python run_daily.py                  # today's ranked picks -> output/YYYY-MM-DD_picks.csv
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
