"""Checks every user's portfolio holdings against the swing-trade sell
triggers (signals.chart_indicators.evaluate_sell_triggers -- trend break,
momentum+strength fade, bearish OBV divergence, target/stop hit) and emails
an alert the moment one fires. Dedup'd per (user, symbol, day) exactly like
notify/portfolio_alerts.py's loss-alert check, so a holding sitting in
sell-trigger territory all day doesn't spam -- one alert per holding per day."""
import json
from datetime import date

from common.utils import get_logger
from notify.email_alert import send_email
from signals.chart_indicators import compute_chart_payload, swing_trade_verdict
from signals.portfolio import PORTFOLIO_DIR, all_usernames, get_user_email, load_portfolio

log = get_logger(__name__)

SELL_ALERTED_TODAY_PATH = PORTFOLIO_DIR / "sell_alerted_today.json"


def _load_alerted() -> dict:
    if not SELL_ALERTED_TODAY_PATH.exists():
        return {}
    try:
        data = json.loads(SELL_ALERTED_TODAY_PATH.read_text())
    except json.JSONDecodeError:
        return {}
    if data.get("date") != date.today().isoformat():
        return {}  # stale from a previous day -- reset
    return data


def _save_alerted(alerted: dict) -> None:
    PORTFOLIO_DIR.mkdir(parents=True, exist_ok=True)
    alerted["date"] = date.today().isoformat()
    SELL_ALERTED_TODAY_PATH.write_text(json.dumps(alerted))


def all_held_symbols() -> set:
    """Union of every symbol held across every user's portfolio -- the (small)
    universe this check needs OHLC for, not the full NSE listing."""
    symbols = set()
    for username in all_usernames():
        df = load_portfolio(username)
        if not df.empty:
            symbols.update(df["symbol"].unique())
    return symbols


def check_sell_signals(ohlc: dict, scored_targets: dict = None) -> None:
    """ohlc: {symbol: OHLCV DataFrame}, already fetched by the caller (needs
    ~250 days of history for the SMA200 the swing checklist uses -- see
    run_sell_alerts.py). scored_targets: optional {symbol: {'target_price':,
    'stop_loss_price':}} from today's scored CSV, forwarded into the
    target/stop-loss triggers so a hit target still sends an alert even
    though it's good news, not just bad."""
    scored_targets = scored_targets or {}
    alerted = _load_alerted()
    already = set(alerted.get("keys", []))
    newly_alerted = set()

    verdicts = {}
    for symbol, df in ohlc.items():
        if df is None or df.empty or len(df) < 60:
            continue
        payload = compute_chart_payload(df)
        targets = scored_targets.get(symbol, {})
        verdicts[symbol] = swing_trade_verdict(
            payload, target_price=targets.get("target_price"), stop_loss_price=targets.get("stop_loss_price")
        )

    for username in all_usernames():
        df = load_portfolio(username)
        if df.empty:
            continue
        to_addr = get_user_email(username)
        if not to_addr:
            log.info("User %s holds stocks but no alert email set -- skipping sell-signal check", username)
            continue

        for _, row in df.iterrows():
            symbol = row["symbol"]
            v = verdicts.get(symbol)
            if not v or not v["sell_triggers"]:
                continue
            key = f"{username}:{symbol}:{date.today().isoformat()}"
            if key in already:
                continue

            reasons = "\n".join(f"- {t['label']}: {t['detail']}" for t in v["sell_triggers"])
            labels = ", ".join(t["label"] for t in v["sell_triggers"])
            subject = f"SELL signal: {symbol} -- {labels}"
            body = (
                f"Your holding in {symbol} ({row['quantity']:g} shares, bought at Rs {row['buy_price']:.2f}) "
                f"has triggered a sell signal:\n\n{reasons}\n\n"
                f"This is an automated technical signal (swing-trade checklist), not investment advice -- "
                f"verify before acting. See the full breakdown on the dashboard's chart page for {symbol}."
            )
            if send_email(to_addr, subject, body):
                newly_alerted.add(key)

    if newly_alerted:
        alerted["keys"] = list(already | newly_alerted)
        _save_alerted(alerted)
