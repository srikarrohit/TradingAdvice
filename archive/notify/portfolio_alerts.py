"""Checks every user's portfolio for heavy losses and emails an alert.
Dedup'd per (user, symbol, day) so a stock sitting below the threshold all
day doesn't re-trigger an email on every 15-minute run -- one alert per
holding per day is enough to act on."""
import json
from datetime import date

from common.utils import ROOT, get_logger
from notify.email_alert import send_email
from signals.portfolio import PORTFOLIO_DIR, all_usernames, compute_pnl, get_user_email, load_portfolio

log = get_logger(__name__)

ALERTED_TODAY_PATH = PORTFOLIO_DIR / "alerted_today.json"


def _load_alerted() -> dict:
    if not ALERTED_TODAY_PATH.exists():
        return {}
    try:
        data = json.loads(ALERTED_TODAY_PATH.read_text())
    except json.JSONDecodeError:
        return {}
    if data.get("date") != date.today().isoformat():
        return {}  # stale from a previous day -- reset
    return data


def _save_alerted(alerted: dict) -> None:
    PORTFOLIO_DIR.mkdir(parents=True, exist_ok=True)
    alerted["date"] = date.today().isoformat()
    ALERTED_TODAY_PATH.write_text(json.dumps(alerted))


def check_all_portfolios(current_prices: dict, loss_threshold_pct: float = -5.0) -> None:
    alerted = _load_alerted()
    already = set(alerted.get("keys", []))
    newly_alerted = set()

    for username in all_usernames():
        df = load_portfolio(username)
        if df.empty:
            continue
        df = compute_pnl(df, current_prices)
        losers = df.dropna(subset=["pnl_pct"])
        losers = losers[losers["pnl_pct"] <= loss_threshold_pct]
        if losers.empty:
            continue

        to_addr = get_user_email(username)
        if not to_addr:
            log.info("User %s has %d losing holdings but no alert email set -- skipping", username, len(losers))
            continue

        for _, row in losers.iterrows():
            key = f"{username}:{row['symbol']}:{date.today().isoformat()}"
            if key in already:
                continue
            subject = f"SELL alert: {row['symbol']} down {row['pnl_pct']:.1f}%"
            body = (
                f"{row['symbol']} is down {row['pnl_pct']:.1f}% from your buy price of "
                f"Rs {row['buy_price']:.2f} (current: Rs {row['current_price']:.2f}, "
                f"{row['quantity']:g} shares, unrealized P&L: Rs {row['pnl_abs']:.2f}).\n\n"
                f"This is an automated threshold alert (loss > {abs(loss_threshold_pct):.0f}%), "
                f"not investment advice -- verify before acting."
            )
            if send_email(to_addr, subject, body):
                newly_alerted.add(key)

    if newly_alerted:
        alerted["keys"] = list(already | newly_alerted)
        _save_alerted(alerted)
