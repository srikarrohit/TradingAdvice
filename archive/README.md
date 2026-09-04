# Archive

Everything here used to live at the repo root. It's being ported to Rust
(`rust/`) as the live API/business-logic layer; Python is being narrowed down
to just `backtest/` (model training).

This is **not dead code yet** — `backtest/backtest.py` and a few other
`backtest/*.py` scripts still import from `data/` and `signals/` here (via
the `sys.path` shim in `common/utils.py`) to compute historical features for
training. Once the Rust `data`/`signals` crates can export a
`feature_history.csv` equivalent, `backtest/train_model.py` switches to that,
the shim in `common/utils.py` gets removed, and this directory becomes pure
historical reference with nothing importing from it.

See `rust/` for the in-progress Rust port and the migration plan for the
phased build-out order.
