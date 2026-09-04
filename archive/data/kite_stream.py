"""Real-time tick streaming via Kite's WebSocket ticker (KiteTicker) --
everywhere else in this app pulls prices via REST polling on a cron (5-min
bars at best), this maintains a persistent live connection for genuine
sub-minute volume, not an approximation from periodic snapshots.

Runs as a background thread inside the Flask dashboard process (KiteTicker's
own `connect(threaded=True)` manages that thread). Subscribes lazily to
whatever symbols the chart page has recently been asked to show -- not the
whole NSE universe, which would be both wasteful and hit Kite's per-connection
subscription limits for no benefit, since this is a single-stock chart-page
feature, not a bulk scoring one.

Gracefully does nothing if Kite isn't configured (KITE_API_KEY unset) or the
daily access token / websocket connection fails -- callers should treat
get_live_volume() returning None as "fall back to the polled 5-min data",
never as an error to surface to the user."""
import os
import statistics
import threading
import time
from collections import defaultdict, deque
from datetime import datetime
from zoneinfo import ZoneInfo

from common.utils import get_logger, load_config
from notify.email_alert import send_email
from notify.kite_health import _within_market_hours

log = get_logger(__name__)
IST = ZoneInfo("Asia/Kolkata")

_lock = threading.Lock()
_ticker = None
_start_attempted = False
_instrument_map = {}    # tradingsymbol -> instrument_token
_token_to_symbol = {}   # instrument_token -> tradingsymbol
_tick_history = defaultdict(lambda: deque(maxlen=3000))  # symbol -> deque[(datetime, price, cumulative_day_volume)]
_subscribed = set()     # currently-streaming symbols (chart-page views + pulse leaderboard), MODE_FULL
_last_viewed = {}        # symbol -> unix time last watch() call
_pinned = set()           # symbols exempt from idle unsubscribe (the pulse leaderboard -- see watch_pulse_leaders)
_spike_flagged_at = {}   # symbol -> unix time last flagged is_spike=True (see get_spike_signal's cooldown)
_minute_snapshots = defaultdict(dict)   # symbol -> {minute_epoch: cumulative_day_volume} -- see _on_ticks
_minute_snapshots_day = {}   # symbol -> date currently held in _minute_snapshots[symbol] (cleared on day change)

IDLE_TIMEOUT_SECONDS = 300  # unsubscribe an unpinned symbol nobody's viewed on the chart page in 5 min
PULSE_WINDOW_SECONDS = 300   # ~5 min rolling window for live buy/sell classification, matching the polled bar length
SPIKE_COOLDOWN_SECONDS = 300   # once flagged, don't re-flag the same symbol as a FRESH spike for this long

# Disconnect alerting -- KiteTicker auto-reconnects on its own (reconnect=True
# by default) so a bare on_close firing is often just a normal, transient
# blip, not a real outage. DISCONNECT_GRACE_SECONDS debounces that: only
# alert if it's STILL disconnected after the grace window, and only once per
# outage (mirrors notify/kite_health.py's one-email-down/one-email-up
# pattern, just kept in-memory here since this module lives inside the
# single long-running Flask process instead of a per-invocation script).
DISCONNECT_GRACE_SECONDS = 90
_connected = False
_disconnect_alerted = False
_disconnected_since = None
_grace_timer = None


def _on_ticks(ws, ticks):
    now = datetime.now(IST)
    today = now.date()
    minute_bucket = int(now.timestamp() // 60)
    with _lock:
        for t in ticks:
            symbol = _token_to_symbol.get(t.get("instrument_token"))
            vol = t.get("volume_traded") if t.get("volume_traded") is not None else t.get("volume")
            price = t.get("last_price")
            if symbol is None or vol is None or price is None:
                continue
            _tick_history[symbol].append((now, float(price), float(vol)))
            # A separate, compact per-MINUTE snapshot series, independent of
            # the raw tick deque's maxlen=3000 cap -- a genuinely busy stock
            # can blow through 3000 ticks in well under an hour, which would
            # silently make "today's flat baseline" actually mean "the last
            # 20-30 minutes" for exactly the stocks most worth watching. This
            # holds at most ~375 entries/day/symbol (one per minute), so it
            # can cover the WHOLE day for every pinned symbol at negligible
            # memory cost -- see get_spike_signal's noise-band baseline.
            if _minute_snapshots_day.get(symbol) != today:
                _minute_snapshots[symbol].clear()
                _minute_snapshots_day[symbol] = today
            _minute_snapshots[symbol][minute_bucket] = float(vol)


def _on_connect(ws, response):
    global _connected, _disconnect_alerted, _disconnected_since, _grace_timer
    log.info("Kite ticker connected")
    with _lock:
        tokens = [_instrument_map[s] for s in _subscribed if s in _instrument_map]
        was_alerted = _disconnect_alerted
        _connected = True
        _disconnect_alerted = False
        _disconnected_since = None
        if _grace_timer:
            _grace_timer.cancel()
            _grace_timer = None
    if tokens:
        ws.subscribe(tokens)
        ws.set_mode(ws.MODE_FULL, tokens)
    if was_alerted:
        log.info("Kite live ticker recovered after an alerted outage")
        send_email(
            os.environ.get("GMAIL_USER"),
            "✅ Zerodha (Kite) live stream recovered",
            "The Kite WebSocket ticker (real-time chart-page volume) has reconnected."
        )


def _on_close(ws, code, reason):
    global _connected, _disconnected_since, _grace_timer
    log.warning("Kite ticker closed: %s %s", code, reason)
    with _lock:
        _connected = False
        if _disconnected_since is None:
            _disconnected_since = time.time()
        if _grace_timer is None:
            _grace_timer = threading.Timer(DISCONNECT_GRACE_SECONDS, _check_still_down, args=(code, reason))
            _grace_timer.daemon = True
            _grace_timer.start()


def _on_error(ws, code, reason):
    log.warning("Kite ticker error: %s %s", code, reason)


def _check_still_down(code, reason):
    """Fires DISCONNECT_GRACE_SECONDS after a disconnect -- if on_connect
    hasn't fired again by then (KiteTicker's own auto-reconnect failed to
    recover it), this is a real outage worth a human's attention, not a
    normal reconnect blip."""
    global _disconnect_alerted, _grace_timer
    with _lock:
        _grace_timer = None
        still_down = not _connected
        already_alerted = _disconnect_alerted
        down_since = _disconnected_since
        if still_down and not already_alerted:
            _disconnect_alerted = True
    if not still_down or already_alerted:
        return
    if not _within_market_hours():
        log.info("Kite live ticker still down outside market hours -- not alerting")
        return
    log.warning("Kite live ticker still down %ss after disconnect (code=%s reason=%s)", DISCONNECT_GRACE_SECONDS, code, reason)
    send_email(
        os.environ.get("GMAIL_USER"),
        "⚠ Zerodha (Kite) live stream is down",
        f"The Kite WebSocket ticker (real-time chart-page volume) disconnected "
        f"(code={code}, reason={reason}) and hasn't reconnected after {DISCONNECT_GRACE_SECONDS}s, "
        f"during market hours. Chart pages are falling back to the polled 5-min Volume Intensity card, "
        f"so nothing is broken for users, but live volume is unavailable until this recovers. "
        f"Disconnected since: {datetime.fromtimestamp(down_since, IST).strftime('%H:%M:%S') if down_since else 'unknown'} IST.\n\n"
        "You'll get one more email when it reconnects."
    )


def _ensure_started(cfg: dict = None) -> bool:
    """Lazily mints a token, fetches the instrument list, and opens the
    websocket connection on first use -- not at import time, so a plain
    `import data.kite_stream` never touches the network or requires Kite to
    be configured. Only ever attempts this once per process; if it fails
    (Kite not configured, auth broken), every later call is a cheap no-op
    rather than retrying a broken connection on every chart-page view."""
    global _ticker, _start_attempted, _instrument_map, _token_to_symbol
    with _lock:
        if _ticker is not None:
            return True
        if _start_attempted:
            return False
        _start_attempted = True

    cfg = cfg or load_config()
    api_key_env = cfg.get("kite", {}).get("api_key_env", "KITE_API_KEY")
    api_key = os.environ.get(api_key_env)
    if not api_key:
        return False

    try:
        from kiteconnect import KiteConnect, KiteTicker
        from data.kite_auth import get_daily_access_token

        access_token = get_daily_access_token(cfg)
        kite = KiteConnect(api_key=api_key)
        kite.set_access_token(access_token)
        instruments = kite.instruments("NSE")
        instrument_map = {i["tradingsymbol"]: i["instrument_token"] for i in instruments}

        ticker = KiteTicker(api_key, access_token)
        ticker.on_ticks = _on_ticks
        ticker.on_connect = _on_connect
        ticker.on_close = _on_close
        ticker.on_error = _on_error

        with _lock:
            _instrument_map = instrument_map
            _token_to_symbol = {v: k for k, v in instrument_map.items()}
            _ticker = ticker

        ticker.connect(threaded=True)  # KiteTicker manages its own background thread
        log.info("Kite live ticker started (%d NSE instruments known)", len(instrument_map))
        return True
    except Exception as e:
        log.warning("Kite live ticker unavailable (%s) -- chart pages fall back to polled 5-min volume", e)
        return False


def watch(symbol: str, cfg: dict = None) -> bool:
    """Call whenever a symbol's chart page is viewed -- subscribes it to the
    live tick feed if not already subscribed, and marks it recently-viewed
    so idle cleanup doesn't drop it mid-session. Returns True if the symbol
    is now (or will shortly be) streaming -- Kite configured, token minted,
    symbol recognized. Callers should still expect get_live_volume() to
    return None for the first tick or two even when this returns True.

    `_ensure_started` returning True only means `ticker.connect(threaded=True)`
    was CALLED, not that the websocket handshake has finished yet -- calling
    `.subscribe()` before that handshake completes fails (the underlying
    connection object doesn't exist yet). Rather than treat that timing race
    as a real failure, just record the symbol in `_subscribed`: `_on_connect`
    already subscribes everything in `_subscribed` once the handshake
    actually completes, so a symbol added here gets picked up automatically
    within a second or two regardless of whether the live `.subscribe()`
    call below was possible right now."""
    if not _ensure_started(cfg):
        return False
    with _lock:
        _last_viewed[symbol] = time.time()
        if symbol in _subscribed:
            return True
        token = _instrument_map.get(symbol)
        if token is None:
            return False
        _subscribed.add(symbol)
        already_connected = _connected
    if not already_connected:
        return True  # picked up by _on_connect once the handshake finishes
    try:
        _ticker.subscribe([token])
        _ticker.set_mode(_ticker.MODE_FULL, [token])
        return True
    except Exception as e:
        log.warning("Failed to subscribe %s to live Kite ticker: %s", symbol, e)
        return True  # still recorded in _subscribed -- next reconnect will pick it up


def get_live_volume(symbol: str, window_seconds: int = 30) -> dict:
    """Real traded volume in the last `window_seconds`, from the diff
    between the earliest and latest cumulative day-volume tick inside that
    window (Kite ticks carry cumulative volume-for-the-day, not a per-tick
    size, so a diff over the window is the correct way to get an interval
    volume). Returns None if there aren't yet 2+ ticks to diff (just
    subscribed, or the stock genuinely hasn't traded in the window) --
    callers should fall back to the 5-min-bar card in that case, not show
    a misleading zero."""
    now = datetime.now(IST)
    with _lock:
        history = list(_tick_history.get(symbol, ()))
    if len(history) < 2:
        return None

    cutoff = now.timestamp() - window_seconds
    in_window = [(ts, price, vol) for ts, price, vol in history if ts.timestamp() >= cutoff]
    windowed = True
    if len(in_window) < 2:
        # Thin trading -- not enough ticks landed inside the exact window.
        # Fall back to the single most recent pair we do have, and say so
        # via `windowed=False` rather than silently misrepresent the interval.
        in_window = history[-2:]
        windowed = False

    earliest_ts, _, earliest_vol = in_window[0]
    latest_ts, _, latest_vol = in_window[-1]
    elapsed = (latest_ts - earliest_ts).total_seconds()
    if elapsed <= 0:
        return None
    return {
        "volume_in_window": max(0.0, latest_vol - earliest_vol),
        "window_seconds_requested": window_seconds,
        "window_seconds_actual": round(elapsed, 1),
        "windowed": windowed,
        "cumulative_today": latest_vol,
        "last_tick_age_seconds": round((now - latest_ts).total_seconds(), 1),
        "tick_count": len(history),
    }


def get_live_quote(symbol: str) -> dict:
    """Latest live price + today's cumulative traded volume straight from
    the tick feed -- a simple ticker-strip reading (single point-in-time),
    not the windowed interval calc get_live_volume() does. Returns None if
    the symbol isn't streaming yet (just subscribed, or Kite unavailable)."""
    with _lock:
        history = _tick_history.get(symbol)
        if not history:
            return None
        ts, price, vol = history[-1]
    now = datetime.now(IST)
    return {
        "price": price,
        "cumulative_volume": vol,
        "last_tick_age_seconds": round((now - ts).total_seconds(), 1),
    }


def get_accumulation_signal(symbol: str, lookback_seconds: int = 900, n_buckets: int = 5) -> dict:
    """Distinguishes sustained buying from a single-bar spike: splits the
    live tick buffer's last `lookback_seconds` into `n_buckets` equal
    sub-windows, treats each like a mini-bar (open = first price in the
    bucket, close = last price), and checks whether MOST buckets closed
    higher than they opened -- not just whether the stock is up over the
    whole window, which a single early spike followed by flat/fading price
    could also satisfy. A stock buyers are genuinely holding (absorbing
    supply, not flipping) should show buying persisting across most of the
    window, not concentrated in one burst.

    Returns None if there isn't enough tick history yet to fill at least
    `n_buckets` roughly-populated buckets (just started streaming, or the
    stock is very thin), OR if the ticks available don't yet span at least
    half of `lookback_seconds` of real elapsed time -- a symbol that was
    only just pinned can have plenty of ticks packed into a few seconds,
    which is not the same as having actually watched it accumulate over the
    intended window. Callers should treat either case as "not enough data
    yet," not "not accumulating."

    Returns {"buy_bucket_ratio": 0-1, "buckets_with_data": int, "price_change_pct":
    float (whole-window), "total_volume": float, "is_sustained_buying": bool,
    "window_seconds_actual": float}."""
    now = datetime.now(IST)
    with _lock:
        history = list(_tick_history.get(symbol, ()))
    if len(history) < n_buckets * 2:  # need at least a couple ticks per bucket on average
        return None

    cutoff = now.timestamp() - lookback_seconds
    windowed = [(ts, price, vol) for ts, price, vol in history if ts.timestamp() >= cutoff]
    if len(windowed) < n_buckets * 2:
        windowed = history  # thin trading -- use everything buffered rather than bail out
    if len(windowed) < n_buckets * 2:
        return None

    start_ts = windowed[0][0].timestamp()
    end_ts = windowed[-1][0].timestamp()
    span = end_ts - start_ts
    if span <= 0:
        return None

    # The "thin trading" fallback above is for a stock that's genuinely
    # slow to trade across a real lookback_seconds window -- it is NOT for
    # a symbol that was only just pinned a few seconds ago, which has
    # plenty of ticks per bucket but almost no actual elapsed time behind
    # them. Without this, a freshly-pinned symbol can report "100% of
    # sub-windows buying" off a literal handful of ticks spanning single-digit
    # seconds. Require having actually watched this symbol for a real chunk
    # of the intended lookback before trusting the result.
    if span < lookback_seconds * 0.5:
        return None

    bucket_width = span / n_buckets

    buckets = [[] for _ in range(n_buckets)]
    for ts, price, vol in windowed:
        idx = min(n_buckets - 1, int((ts.timestamp() - start_ts) / bucket_width))
        buckets[idx].append((price, vol))

    buy_buckets = 0
    populated = 0
    for b in buckets:
        if len(b) < 2:
            continue
        populated += 1
        open_price = b[0][0]
        close_price = b[-1][0]
        if close_price >= open_price:
            buy_buckets += 1
    if populated < max(3, n_buckets - 1):  # allow one thin bucket, no more
        return None

    total_volume = max(0.0, windowed[-1][2] - windowed[0][2])
    open_price_overall = windowed[0][1]
    close_price_overall = windowed[-1][1]
    price_change_pct = round((close_price_overall - open_price_overall) / open_price_overall * 100, 3) if open_price_overall else 0.0
    buy_bucket_ratio = round(buy_buckets / populated, 2)

    return {
        "buy_bucket_ratio": buy_bucket_ratio,
        "buckets_with_data": populated,
        "n_buckets": n_buckets,
        "price_change_pct": price_change_pct,
        "total_volume": total_volume,
        # Sustained buying: buying held up across most sub-windows AND price
        # is actually net higher over the whole span -- either alone can be
        # a single spike or noise; both together is the "holding, not
        # flipping" pattern this function exists to catch.
        "is_sustained_buying": buy_bucket_ratio >= 0.7 and price_change_pct > 0,
        "window_seconds_actual": round(span, 1),
    }


def _minute_series_stats_excluding_spikes(minute_snapshots: dict, spike_multiple: float = 2.5, min_buckets: int = 3) -> dict:
    """Volume rate distribution over a per-MINUTE {minute_epoch:
    cumulative_day_volume} snapshot series (see _minute_snapshots),
    EXCLUDING any minute whose rate is a clear outlier (> spike_multiple x
    the median minute rate) before summarizing what's left. A "today's
    average" or "normal day" baseline that still includes the spikes we're
    trying to detect against isn't a normal-day baseline, it's partly the
    spike itself -- this keeps genuine bursts (including earlier ones
    today) out of what counts as "normal."

    Deliberately reads from the compact per-minute series rather than the
    raw tick deque: the raw deque is capped (maxlen=3000) for memory
    reasons, which a genuinely busy stock can fill in well under an hour --
    using it here would silently make "today's flat baseline" mean "the
    last 20-30 minutes" for exactly the stocks most worth watching. The
    per-minute series holds at most ~375 entries/day regardless of tick
    volume, so it can span the WHOLE day.

    Returns {"mean": ..., "std": ..., "n_buckets": ...} -- the "flat line
    with noise" baseline: mean is the typical rate, std is how much it
    naturally wobbles minute-to-minute (0.0 if there's only one usable
    minute). Returns None if there aren't enough minutes to trust the
    result."""
    if len(minute_snapshots) < 2:
        return None
    keys = sorted(minute_snapshots.keys())
    rates = []
    for i in range(1, len(keys)):
        dt = (keys[i] - keys[i - 1]) * 60.0  # minute buckets -> seconds
        if dt <= 0:
            continue
        delta = max(0.0, minute_snapshots[keys[i]] - minute_snapshots[keys[i - 1]])
        rates.append(delta / dt)
    if len(rates) < min_buckets:
        return None
    median_rate = statistics.median(rates)
    if median_rate <= 0:
        return None
    normal_rates = [r for r in rates if r <= median_rate * spike_multiple]
    if not normal_rates:
        return None
    return {
        "mean": statistics.mean(normal_rates),
        "std": statistics.stdev(normal_rates) if len(normal_rates) >= 2 else 0.0,
        "n_buckets": len(normal_rates),
    }


def get_spike_signal(symbol: str, recent_seconds: int = 20, baseline_seconds: int = 600, prev_day_avg_rate: float = None, prev_day_std_rate: float = None) -> dict:
    """The opposite case from get_accumulation_signal: a sudden burst
    happening RIGHT NOW (the last `recent_seconds`, 20s by default --
    deliberately short, a near-instant read rather than one smoothed over
    a much longer window, which lags a genuine burst by however long that
    window is), not sustained buying. Compares the volume RATE (volume per
    second) in that recent window against a NOISE
    BAND built from the stock's own normal trading, PLUS requires that
    volume to be genuinely buy-side dominated (classified tick-by-tick via
    the standard uptick/downtick rule: a tick priced higher than the one
    before it counts its volume as buy-side, lower as sell-side) -- a
    volume surge alone can just as easily be a dump; requiring buy-side
    dominance is what actually distinguishes "backed by buying" from "a lot
    of trading just happened."

    The noise band, not a flat multiplier: a stock's normal trading is a
    flat-ish rate with some natural wobble on top -- a fixed "3x the mean"
    rule fires on ordinary jitter for a stock whose normal rate is itself
    noisy, and is too strict to ever fire for a stock that normally trades
    dead flat. Instead this computes mean AND standard deviation of the
    normal (spike-excluded) rate, and requires the recent rate to clearly
    break out above mean + SPIKE_STD_MULTIPLE*std (a genuine statistical
    outlier), with a minimum floor multiple of the mean as a backstop for
    the near-zero-std case. Source of that mean/std, in priority order:
      1. TODAY's own session, observed COMPLETELY (from the compact
         per-minute snapshot series, not the memory-capped raw tick deque
         -- see _minute_series_stats_excluding_spikes) with outlier minutes
         excluded -- the most accurate source, and grows more accurate
         through the day as more of today accumulates.
      2. `prev_day_avg_rate` / `prev_day_std_rate` (see
         compute_time_of_day_avg_rate), if supplied and today's own history
         isn't long enough yet -- the historical mean/std from prior days
         for THIS SAME time of day (not fixed to market open), since volume
         has strong intraday seasonality and comparing against the wrong
         time-of-day slot -- or a same-day average built from just a few
         minutes -- would be systematically wrong either way. This matters
         just as much right after a service restart wipes the tick buffer
         mid-afternoon as it does at 9:20am.
      3. Neither available: falls back to a plain recent-vs-preceding-10-min
         multiplier check with no noise band at all.

    On top of the noise-band test itself, this ALSO compares the short
    window immediately before "recent" against the same noise band, so a
    burst only just departing from normal (flagged) is told apart from one
    that's already been running for a while (labeled "already running", NOT
    flagged) -- the point being to catch it AS it leaves the noise band,
    not minutes after it already left. AND once a symbol has been flagged
    as a fresh spike, it's suppressed from being flagged again for
    SPIKE_COOLDOWN_SECONDS even if noise momentarily drops the
    immediate-prior reading back under the elevated threshold -- without
    this, a continuing burst can flicker in and out of "fresh" on
    consecutive polls just from tick-level noise crossing a threshold in
    both directions.

    Also requires STILL RISING, not just net-positive: a recent window that
    rose in its first half and has already flattened out or started rolling
    over in its second half is a peak that's already IN, not one still
    forming -- flagging that isn't useful even though the window's overall
    price change is positive. still_rising specifically checks the LATTER
    half of the recent window is still climbing on its own.

    Also requires the BUYING itself to be running hot, not just total
    volume: buy_volume_intensity is the recent buy-side volume RATE vs the
    preceding-window buy-side rate (same idea as volume_rate_ratio, but
    restricted to tick-rule-classified buy-side volume) -- this is
    different from buy_volume_fraction (what SHARE of recent trading was
    buy-side), which a low-volume, mostly-buy-side window can satisfy
    trivially without any real intensity behind it.

    Returns None if there isn't enough tick history to establish both a
    recent window and a baseline. Returns {"volume_rate_ratio": recent
    rate / baseline rate, "ratio_vs_today_avg": recent rate / whichever
    mean was used (None if neither was available), "avg_rate_source":
    "today" | "prev_day_time_of_day" | None, "already_elevated": bool -- the
    short window immediately before "recent" (not the full 10-min baseline,
    which dilutes too much to catch this), OR the cooldown, says this isn't
    a fresh departure, "recent_price_change_pct", "buy_volume_fraction":
    0-1 share of the recent window's volume classified buy-side (context
    only, not the gate), "buy_volume_intensity": recent buy-side rate /
    baseline buy-side rate (the actual gate), "is_spike": bool}."""
    now = datetime.now(IST)
    with _lock:
        history = list(_tick_history.get(symbol, ()))
    if len(history) < 6:
        return None

    recent_cutoff = now.timestamp() - recent_seconds
    baseline_cutoff = now.timestamp() - baseline_seconds
    recent = [(ts, price, vol) for ts, price, vol in history if ts.timestamp() >= recent_cutoff]
    baseline = [(ts, price, vol) for ts, price, vol in history if baseline_cutoff <= ts.timestamp() < recent_cutoff]
    if len(recent) < 2 or len(baseline) < 2:
        return None

    recent_span = (recent[-1][0] - recent[0][0]).total_seconds()
    baseline_span = (baseline[-1][0] - baseline[0][0]).total_seconds()
    if recent_span <= 0 or baseline_span <= 0:
        return None

    recent_volume = max(0.0, recent[-1][2] - recent[0][2])
    baseline_volume = max(0.0, baseline[-1][2] - baseline[0][2])
    recent_rate = recent_volume / recent_span
    baseline_rate = baseline_volume / baseline_span
    if baseline_rate <= 0:
        return None

    rate_ratio = round(recent_rate / baseline_rate, 2)
    recent_open, recent_close = recent[0][1], recent[-1][1]
    recent_price_change_pct = round((recent_close - recent_open) / recent_open * 100, 3) if recent_open else 0.0

    # A net-positive move over the WHOLE recent window isn't enough on its
    # own -- that's also true of a stock that rose in the first half of the
    # window and has already flattened out or started rolling over in the
    # second half (a peak that's already IN, not still forming). Split the
    # recent window in half and require the price to still be climbing in
    # the LATTER half specifically -- a still-rising peak, not one already
    # topped out. Unknown (not enough ticks in the second half to tell) is
    # treated as NOT confirmed rising, same fail-safe as everywhere else.
    recent_midpoint = recent[0][0].timestamp() + recent_span / 2
    second_half = [t for t in recent if t[0].timestamp() >= recent_midpoint]
    still_rising = False
    if len(second_half) >= 2 and second_half[0][1]:
        second_half_change_pct = (second_half[-1][1] - second_half[0][1]) / second_half[0][1] * 100
        still_rising = second_half_change_pct > 0

    # Tick-rule buy/sell classification: each consecutive tick's volume
    # delta counts as buy-side if price ticked up (or held) from the prior
    # tick, sell-side if it ticked down. Classified over BOTH windows so we
    # can measure the INTENSITY of buying -- not just what fraction of
    # recent trading was buy-side (a low-volume window can be 90% buy-side
    # and still be trivial), but whether the actual RATE of buy-side volume
    # right now is elevated vs a normal window, the same way volume_rate_ratio
    # measures it for total volume.
    def _classify(window):
        buy = sell = 0.0
        for i in range(1, len(window)):
            prev_price, prev_vol = window[i - 1][1], window[i - 1][2]
            cur_price, cur_vol = window[i][1], window[i][2]
            delta = max(0.0, cur_vol - prev_vol)
            if delta <= 0:
                continue
            if cur_price >= prev_price:
                buy += delta
            else:
                sell += delta
        return buy, sell

    buy_vol, sell_vol = _classify(recent)
    baseline_buy_vol, _baseline_sell_vol = _classify(baseline)
    total_classified = buy_vol + sell_vol
    buy_volume_fraction = round(buy_vol / total_classified, 2) if total_classified > 0 else None

    buy_recent_rate = buy_vol / recent_span
    baseline_buy_rate = baseline_buy_vol / baseline_span
    buy_volume_intensity = round(buy_recent_rate / baseline_buy_rate, 2) if baseline_buy_rate > 0 else None

    # Noise-band mean/std to compare against -- PREDICT BASED ON BOTH
    # sources when both are available, pooled by sample count, rather than
    # discarding the prior-days history the moment today has a handful of
    # its own buckets: today's own buckets are the more accurate signal
    # (today, not a typical day), but with only a few of them they're noisy;
    # blending with the multi-day historical mean/std steadies that without
    # throwing away what's actually happened today.
    with _lock:
        minute_snapshots = dict(_minute_snapshots.get(symbol, {}))
    today_stats = _minute_series_stats_excluding_spikes(minute_snapshots) if len(minute_snapshots) >= 2 else None

    PREV_DAY_EFFECTIVE_WEIGHT = 6  # how many "today buckets" the historical mean/std counts as, when pooling
    avg_mean = avg_std = None
    avg_rate_source = None
    have_prev_day = prev_day_avg_rate is not None and prev_day_avg_rate > 0
    if today_stats and have_prev_day:
        n = today_stats["n_buckets"]
        w = PREV_DAY_EFFECTIVE_WEIGHT
        avg_mean = (today_stats["mean"] * n + prev_day_avg_rate * w) / (n + w)
        prev_std = prev_day_std_rate if prev_day_std_rate is not None else today_stats["std"]
        avg_std = (today_stats["std"] * n + prev_std * w) / (n + w)
        avg_rate_source = "today+prev_day_blend"
    elif today_stats:
        avg_mean, avg_std = today_stats["mean"], today_stats["std"]
        avg_rate_source = "today"
    elif have_prev_day:
        avg_mean = prev_day_avg_rate
        avg_std = prev_day_std_rate if prev_day_std_rate is not None else 0.0
        avg_rate_source = "prev_day_time_of_day"

    # "Already elevated" needs to be checked against a SHORT window right
    # before "recent" (matching recent_seconds), NOT the 600s baseline --
    # a spike that started even 2-3 minutes ago is still mostly diluted by
    # normal trading across a full 10-minute baseline, so that comparison
    # almost never trips and a spike that's been running for minutes keeps
    # reading as "fresh" on every poll. A short immediate-prior window
    # actually catches it.
    immediate_prior_cutoff = now.timestamp() - 2 * recent_seconds
    immediate_prior = [(ts, price, vol) for ts, price, vol in history if immediate_prior_cutoff <= ts.timestamp() < recent_cutoff]

    SPIKE_STD_MULTIPLE = 3.0   # genuine statistical outlier: 3 std above the mean
    SPIKE_FLOOR_MULTIPLE = 1.8  # backstop for the near-zero-std case (stock trades almost perfectly flat)
    ALREADY_ELEVATED_STD_MULTIPLE = 1.5

    ratio_vs_today_avg = None
    already_elevated = False
    spike_threshold = None
    if avg_mean is not None and avg_mean > 0:
        ratio_vs_today_avg = round(recent_rate / avg_mean, 2)
        spike_threshold = max(avg_mean + SPIKE_STD_MULTIPLE * avg_std, avg_mean * SPIKE_FLOOR_MULTIPLE)
        elevated_threshold = max(avg_mean + ALREADY_ELEVATED_STD_MULTIPLE * avg_std, avg_mean * SPIKE_FLOOR_MULTIPLE)
        if len(immediate_prior) >= 2:
            immediate_prior_span = (immediate_prior[-1][0] - immediate_prior[0][0]).total_seconds()
            immediate_prior_volume = max(0.0, immediate_prior[-1][2] - immediate_prior[0][2])
            if immediate_prior_span > 0:
                immediate_prior_rate = immediate_prior_volume / immediate_prior_span
                # the window right before "recent" was ALREADY outside the
                # noise band -- this isn't a fresh departure, it's a spike
                # that was already underway.
                already_elevated = immediate_prior_rate >= elevated_threshold
        else:
            # no tick history for the immediate-prior window at all (e.g.
            # this symbol was only just pinned) -- can't rule out that the
            # burst was already running, so don't claim it's fresh either.
            already_elevated = True

    if spike_threshold is not None:
        # a noise band (today's own, blended, or the prior-days fallback --
        # see avg_rate_source) is available and trustworthy: require the
        # recent rate to clearly break OUT of it (not just above a flat
        # multiple of the mean) that WASN'T already broken out in the
        # window just before this one, backed by buying volume itself
        # running well above its own normal rate (not just "most of a
        # quiet window happened to be buy-side").
        is_spike = (
            recent_rate >= spike_threshold
            and not already_elevated
            and recent_price_change_pct >= 0.05
            and still_rising
            and buy_volume_intensity is not None
            and buy_volume_intensity >= 3.0
        )
    else:
        # no noise band available at all (early in the session, no prior-day
        # history either) -- fall back to the recent-vs-preceding-10-min
        # multiplier check only, with no noise band.
        is_spike = (
            rate_ratio >= 3.0
            and recent_price_change_pct >= 0.05
            and still_rising
            and buy_volume_intensity is not None
            and buy_volume_intensity >= 3.0
        )

    # Cooldown: once flagged as a fresh spike, don't flag the SAME symbol
    # again for SPIKE_COOLDOWN_SECONDS, even if the immediate-prior reading
    # momentarily dips back under the elevated threshold from tick-level
    # noise -- without this, a burst that's genuinely still running can
    # flicker in and out of "fresh" on consecutive 2s polls.
    with _lock:
        last_flagged = _spike_flagged_at.get(symbol)
    in_cooldown = last_flagged is not None and (now.timestamp() - last_flagged) < SPIKE_COOLDOWN_SECONDS
    if in_cooldown:
        already_elevated = True
        is_spike = False
    elif is_spike:
        with _lock:
            _spike_flagged_at[symbol] = now.timestamp()

    # Stage is a rough read (not a claim about what happens next -- see the
    # module-level warning that none of this predicts anything).
    if already_elevated:
        stage = "Already running (not a fresh onset)"
    elif rate_ratio >= 5.0:
        stage = "Mid / strong"
    elif rate_ratio >= 3.0:
        stage = "Early"
    else:
        stage = "Building"

    # Plain volume numbers, not just ratios -- "average ~100, spiking at
    # ~500" is what a reader actually wants to see, scaled to shares-per-
    # minute (a per-second rate is an awkward, near-illegible number for
    # most stocks).
    avg_volume_per_min = round(avg_mean * 60, 0) if avg_mean is not None else None
    recent_volume_per_min = round(recent_rate * 60, 0)

    return {
        "volume_rate_ratio": rate_ratio,
        "ratio_vs_today_avg": ratio_vs_today_avg,
        "avg_rate_source": avg_rate_source,
        "avg_volume_per_min": avg_volume_per_min,
        "recent_volume_per_min": recent_volume_per_min,
        "already_elevated": already_elevated,
        "recent_price_change_pct": recent_price_change_pct,
        "recent_seconds_actual": round(recent_span, 1),
        "recent_volume": recent_volume,
        "price": recent_close,
        "stage": stage,
        "buy_volume_fraction": buy_volume_fraction,
        "buy_volume_intensity": buy_volume_intensity,
        "still_rising": still_rising,
        # Broke out of the noise band (today's own, blended with prior-day
        # history, or the prior-day fallback alone -- see avg_rate_source),
        # just now (the window right before this one hadn't already broken
        # out, and this same symbol hasn't been flagged in the last
        # SPIKE_COOLDOWN_SECONDS), price STILL climbing in the latter half
        # of the recent window specifically (not a peak that's already IN),
        # and the BUYING itself running well above its own normal rate.
        # Falls back to a plain 10-min-baseline multiplier check when no
        # noise band is available at all.
        "is_spike": bool(is_spike),
    }


def get_spike_reversal_signal(symbol: str, sell_recent_seconds: int = 20, min_pullback_pct: float = 0.15) -> dict:
    """The follow-up view to get_spike_signal: once a symbol has been
    flagged as a fresh spike (see SPIKE_COOLDOWN_SECONDS / the cooldown
    state get_spike_signal maintains in _spike_flagged_at), this tracks
    whether it's now REVERSING -- price pulling back from the highest point
    it's reached SINCE that flag, with sell-side volume actually dominating
    the pullback (the same tick-rule uptick/downtick classification used
    for buy-side elsewhere, applied to the sell side here) -- not just
    "price is a little off its high," which happens constantly from
    ordinary noise and proves nothing on its own.

    Deliberately scoped to symbols currently within SPIKE_COOLDOWN_SECONDS
    of their last is_spike flag -- this is a follow-up view for a spike
    that JUST happened, not a general reversal scanner across the whole
    watchlist.

    Returns None if the symbol wasn't recently flagged as a spike, or there
    isn't enough tick history since that flag to tell. Returns
    {"peak_price", "current_price", "pullback_pct", "seconds_since_spike",
    "sell_volume_fraction": 0-1 share of the recent window's volume
    classified sell-side, "is_reversing": bool}."""
    now = datetime.now(IST)
    with _lock:
        flagged_at = _spike_flagged_at.get(symbol)
        history = list(_tick_history.get(symbol, ()))
    if flagged_at is None or (now.timestamp() - flagged_at) > SPIKE_COOLDOWN_SECONDS:
        return None

    since_flag = [(ts, price, vol) for ts, price, vol in history if ts.timestamp() >= flagged_at]
    if len(since_flag) < 4:
        return None

    peak_price = max(price for _, price, _ in since_flag)
    current_price = since_flag[-1][1]
    if peak_price <= 0:
        return None
    pullback_pct = round((peak_price - current_price) / peak_price * 100, 3)

    # Sell-side classification over a short recent window (mirrors the
    # buy-side check in get_spike_signal), to confirm the pullback is
    # actually being sold into right now, not just a quiet drift.
    recent_cutoff = now.timestamp() - sell_recent_seconds
    recent = [(ts, price, vol) for ts, price, vol in since_flag if ts.timestamp() >= recent_cutoff]
    buy_vol = sell_vol = 0.0
    for i in range(1, len(recent)):
        prev_price, prev_vol = recent[i - 1][1], recent[i - 1][2]
        cur_price, cur_vol = recent[i][1], recent[i][2]
        delta = max(0.0, cur_vol - prev_vol)
        if delta <= 0:
            continue
        if cur_price >= prev_price:
            buy_vol += delta
        else:
            sell_vol += delta
    total_classified = buy_vol + sell_vol
    sell_volume_fraction = round(sell_vol / total_classified, 2) if total_classified > 0 else None

    is_reversing = (
        pullback_pct >= min_pullback_pct
        and current_price < peak_price
        and sell_volume_fraction is not None
        and sell_volume_fraction >= 0.55
    )

    return {
        "peak_price": round(peak_price, 2),
        "current_price": round(current_price, 2),
        "pullback_pct": pullback_pct,
        "seconds_since_spike": round(now.timestamp() - flagged_at, 1),
        "sell_volume_fraction": sell_volume_fraction,
        # A real pullback off the post-spike peak (not just noise), price
        # genuinely below that peak right now, AND sell-side volume
        # actually dominating the pullback window -- NOT a prediction the
        # reversal continues, just a confirmed read that it's started.
        "is_reversing": bool(is_reversing),
    }


def get_dip_reversal_signal(symbol: str, lookback_seconds: int = 900, min_dip_pct: float = 0.3, min_bounce_pct: float = 0.1) -> dict:
    """"Buy the dip" trigger: finds the highest and, AFTER that high, the
    lowest price within the lookback window (the pullback), then checks
    whether price is now bouncing back up off that low. Requires the dip
    to be a real pullback (at least `min_dip_pct` below the prior high, not
    noise) and requires the current price to have already recovered at
    least `min_bounce_pct` off the low (confirmation the bounce is
    happening now, not a prediction that it will).

    Returns None without enough tick history. Returns {"high_price",
    "low_price", "dip_pct", "bounce_pct", "current_price",
    "is_buy_the_dip": bool}."""
    now = datetime.now(IST)
    with _lock:
        history = list(_tick_history.get(symbol, ()))
    if len(history) < 6:
        return None

    cutoff = now.timestamp() - lookback_seconds
    windowed = [(ts, price, vol) for ts, price, vol in history if ts.timestamp() >= cutoff]
    if len(windowed) < 6:
        windowed = history
    if len(windowed) < 6:
        return None

    high_idx = max(range(len(windowed)), key=lambda i: windowed[i][1])
    high_price = windowed[high_idx][1]
    after_high = windowed[high_idx:]
    if len(after_high) < 2:
        return None  # the high IS the latest tick -- nothing to bounce off yet

    low_idx = min(range(len(after_high)), key=lambda i: after_high[i][1])
    low_price = after_high[low_idx][1]
    current_price = windowed[-1][1]

    if high_price <= 0 or low_price <= 0:
        return None
    dip_pct = round((high_price - low_price) / high_price * 100, 3)
    bounce_pct = round((current_price - low_price) / low_price * 100, 3) if low_price else 0.0

    return {
        "high_price": high_price,
        "low_price": low_price,
        "current_price": current_price,
        "dip_pct": dip_pct,
        "bounce_pct": bounce_pct,
        # A real pullback (not noise) that's now confirmed bouncing --
        # bounce_pct > 0 alone would fire on any single uptick; requiring
        # min_bounce_pct is a small confirmation buffer against reacting to
        # one wobble.
        "is_buy_the_dip": dip_pct >= min_dip_pct and bounce_pct >= min_bounce_pct,
    }


def watch_pulse_leaders(symbols: list, cfg: dict = None) -> list:
    """Subscribes a SMALL set of symbols (the current top-N by traded volume,
    from the existing polled market_volume_pulse leaderboard -- see
    dashboard/app.py's herd() route) to the live tick feed, pinned so the
    normal 5-min idle-unsubscribe never drops them while the Herd page keeps
    getting viewed. Deliberately not the whole market: a handful of symbols
    keeps this on the same lightweight footing as a single chart-page view,
    just multiplied by ~10-20, not by thousands. Returns the subset that's
    actually streaming (Kite configured + symbol recognized)."""
    watching = []
    for symbol in symbols:
        with _lock:
            _pinned.add(symbol)
        if watch(symbol, cfg):
            watching.append(symbol)
    return watching


def get_live_pulse_rows(symbols: list, window_seconds: int = PULSE_WINDOW_SECONDS) -> list:
    """Builds the same {"symbol", "volume", "side", "bar_return_pct", "price"}
    rows signals.momentum_shift.aggregate_pulse_rows() expects, but from a
    rolling live-tick window instead of a polled 5-min bar: "open" is the
    earliest price inside the window, "close" is the latest, side is
    buy/sell by the same close>=open convention the polled path already
    uses. Only returns rows for symbols with enough live tick history --
    callers should treat a short/empty result as "not streaming yet, use
    the polled fallback for these," same pattern as get_live_volume()."""
    now = datetime.now(IST)
    cutoff = now.timestamp() - window_seconds
    rows = []
    with _lock:
        snapshot = {s: list(_tick_history.get(s, ())) for s in symbols}
    for symbol, history in snapshot.items():
        if len(history) < 2:
            continue
        in_window = [(ts, price, vol) for ts, price, vol in history if ts.timestamp() >= cutoff]
        if len(in_window) < 2:
            in_window = history[-2:]
        open_price = in_window[0][1]
        close_price = in_window[-1][1]
        open_vol = in_window[0][2]
        close_vol = in_window[-1][2]
        volume = max(0.0, close_vol - open_vol)
        if volume <= 0 or not open_price:
            continue
        rows.append({
            "symbol": symbol,
            "volume": volume,
            "side": "buy" if close_price >= open_price else "sell",
            "bar_return_pct": round((close_price - open_price) / open_price * 100, 3),
            "price": close_price,
        })
    return rows


def get_pinned_symbols() -> list:
    """Currently-pinned symbols (the live pulse leaderboard watchlist --
    see watch_pulse_leaders) -- used by the fast JSON polling endpoint to
    know what to recompute on every 1-2s tick without needing to re-derive
    the watchlist (that only needs refreshing as often as the polled
    leaderboard itself changes, not on every fast poll)."""
    with _lock:
        return sorted(_pinned)


def unsubscribe_idle(idle_seconds: int = IDLE_TIMEOUT_SECONDS) -> None:
    """Drops symbols nobody's viewed on the chart page recently, keeping the
    live feed to an actual watchlist instead of growing unbounded over a
    trading day. Cheap to call on every chart-page request -- most calls
    find nothing to do."""
    if _ticker is None:
        return
    now = time.time()
    with _lock:
        stale = [s for s, last in _last_viewed.items() if now - last > idle_seconds and s not in _pinned]
        for s in stale:
            _subscribed.discard(s)
            _last_viewed.pop(s, None)
    for s in stale:
        token = _instrument_map.get(s)
        if token:
            try:
                _ticker.unsubscribe([token])
            except Exception:
                pass
