"""Per-user portfolio storage and P&L computation. Each dashboard login
(identified by its Basic Auth username) gets its own holdings file and its
own alert email -- nothing here is shared across users."""
import json
from datetime import date
from pathlib import Path

import pandas as pd

from common.utils import ROOT, get_logger

log = get_logger(__name__)

PORTFOLIO_DIR = ROOT / "data_cache" / "portfolios"
EMAILS_PATH = PORTFOLIO_DIR / "emails.json"
COLUMNS = ["symbol", "quantity", "buy_price", "buy_date"]


def _portfolio_path(username: str) -> Path:
    PORTFOLIO_DIR.mkdir(parents=True, exist_ok=True)
    safe = "".join(c for c in username if c.isalnum() or c in "-_")
    return PORTFOLIO_DIR / f"{safe}.csv"


def load_portfolio(username: str) -> pd.DataFrame:
    path = _portfolio_path(username)
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(path)


def save_portfolio(username: str, df: pd.DataFrame) -> None:
    df.to_csv(_portfolio_path(username), index=False)


def add_holding(username: str, symbol: str, quantity: float, buy_price: float, buy_date: str = None) -> None:
    df = load_portfolio(username)
    new_row = pd.DataFrame([{
        "symbol": symbol.strip().upper(),
        "quantity": float(quantity),
        "buy_price": float(buy_price),
        "buy_date": buy_date or date.today().isoformat(),
    }])
    df = pd.concat([df, new_row], ignore_index=True)
    save_portfolio(username, df)


def remove_holding(username: str, symbol: str) -> None:
    df = load_portfolio(username)
    df = df[df["symbol"] != symbol.strip().upper()]
    save_portfolio(username, df)


def compute_pnl(df: pd.DataFrame, current_prices: dict) -> pd.DataFrame:
    if df.empty:
        return df.assign(current_price=[], pnl_pct=[], pnl_abs=[])
    df = df.copy()
    df["current_price"] = df["symbol"].map(current_prices)
    df["pnl_pct"] = (df["current_price"] / df["buy_price"] - 1) * 100
    df["pnl_abs"] = (df["current_price"] - df["buy_price"]) * df["quantity"]
    return df


def all_usernames() -> list:
    PORTFOLIO_DIR.mkdir(parents=True, exist_ok=True)
    return [p.stem for p in PORTFOLIO_DIR.glob("*.csv")]


def get_user_email(username: str) -> str:
    if not EMAILS_PATH.exists():
        return ""
    try:
        return json.loads(EMAILS_PATH.read_text()).get(username, "")
    except json.JSONDecodeError:
        return ""


def set_user_email(username: str, email: str) -> None:
    PORTFOLIO_DIR.mkdir(parents=True, exist_ok=True)
    emails = {}
    if EMAILS_PATH.exists():
        try:
            emails = json.loads(EMAILS_PATH.read_text())
        except json.JSONDecodeError:
            pass
    emails[username] = email.strip()
    EMAILS_PATH.write_text(json.dumps(emails, indent=2))
