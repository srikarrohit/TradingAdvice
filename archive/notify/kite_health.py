"""Alerts when Zerodha (Kite) order-book data stops flowing into the
pipeline -- get_buy_sell_pct (data/price_fetch.py) fails silently by design
(it's an enrichment, not a required dependency: a bad daily access token or
an outage just makes it log a warning and return {}), which means a real
problem (expired token, changed password, Kite API issue) can go unnoticed
indefinitely since nothing reads the cron logs. This makes it noisy exactly
once when the feed actually breaks, and once again when it recovers --
never every 15 minutes while it stays broken.

State lives in data_cache/kite_health_state.json: {"status": "ok"|"down",
"since_date": "YYYY-MM-DD"}. Only relevant if Kite is actually configured
(KITE_API_KEY set) -- if it's never been set up, there's nothing to alert
about."""
import json
import os
from datetime import date, datetime, time as dtime
from zoneinfo import ZoneInfo

from common.utils import ROOT, get_logger, load_config
from notify.email_alert import send_email

log = get_logger(__name__)

STATE_PATH = ROOT / "data_cache" / "kite_health_state.json"
MIN_COVERAGE_RATIO = 0.10  # below this fraction of requested symbols returning data counts as "down"
MIN_REQUESTED_TO_JUDGE = 10  # too small a batch to distinguish "down" from "a few illiquid symbols with no quote"

IST = ZoneInfo("Asia/Kolkata")
MARKET_OPEN = dtime(9, 15)
MARKET_CLOSE = dtime(15, 30)


def _within_market_hours(now_ist: datetime = None) -> bool:
    """Kite's order-book quote() legitimately returns empty bid/ask
    quantities outside NSE trading hours (weekends, before 09:15, after
    15:30) -- that's expected, not a broken feed. Judging health outside
    this window would false-positive on every single off-hours run,
    including run_daily.py's cron (which fires all day, not just during
    market hours) and any manual --force test."""
    now_ist = now_ist or datetime.now(IST)
    return now_ist.weekday() < 5 and MARKET_OPEN <= now_ist.time() <= MARKET_CLOSE


def _load_state() -> dict:
    if STATE_PATH.exists():
        try:
            return json.loads(STATE_PATH.read_text())
        except Exception:
            pass
    return {"status": "ok", "since_date": None}


def _save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state))


def check_kite_data_health(buy_sell_result: dict, symbols_requested: list, cfg: dict = None) -> None:
    cfg = cfg or load_config()
    api_key_env = cfg.get("kite", {}).get("api_key_env", "KITE_API_KEY")
    if not os.environ.get(api_key_env):
        return  # Kite was never configured -- nothing to monitor
    if len(symbols_requested) < MIN_REQUESTED_TO_JUDGE:
        return
    if not _within_market_hours():
        return  # empty quotes outside NSE hours are expected, not a failure -- see _within_market_hours

    coverage = len(buy_sell_result) / len(symbols_requested)
    is_down_now = coverage < MIN_COVERAGE_RATIO
    state = _load_state()
    today = str(date.today())
    to_addr = os.environ.get("GMAIL_USER")

    if is_down_now and state["status"] != "down":
        log.warning("Kite order-book data appears down: %d/%d symbols returned data (%.0f%% coverage)",
                    len(buy_sell_result), len(symbols_requested), coverage * 100)
        send_email(
            to_addr,
            "⚠ Zerodha (Kite) data feed appears down",
            f"Order-book buy/sell %% enrichment got data for only {len(buy_sell_result)}/{len(symbols_requested)} "
            f"symbols ({coverage * 100:.0f}%%) on this run, as of {today}.\n\n"
            "Likely cause: the daily Kite access token failed to refresh (expired login/2FA/TOTP), the "
            "API key/secret changed, or Kite is having an outage. Check data/kite_auth.py's daily token "
            "flow and the KITE_* env vars on the server.\n\n"
            "This is a non-critical enrichment (order-flow falls back to an ADX/DI proxy in Market Pressure "
            "Score when it's unavailable) -- the rest of the pipeline keeps running normally. You'll get one "
            "more email when it's flowing again."
        )
        _save_state({"status": "down", "since_date": today})
    elif not is_down_now and state["status"] == "down":
        log.info("Kite order-book data has recovered: %d/%d symbols (%.0f%% coverage)",
                  len(buy_sell_result), len(symbols_requested), coverage * 100)
        send_email(
            to_addr,
            "✅ Zerodha (Kite) data feed recovered",
            f"Order-book buy/sell %% enrichment is working again as of {today} "
            f"({len(buy_sell_result)}/{len(symbols_requested)} symbols, {coverage * 100:.0f}%% coverage). "
            f"It had been down since {state.get('since_date') or 'an earlier run'}."
        )
        _save_state({"status": "ok", "since_date": None})
