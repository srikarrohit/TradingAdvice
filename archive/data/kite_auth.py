"""Mints a fresh Kite Connect access_token each day.

Kite access tokens expire daily and the normal flow needs an interactive browser
login + 2FA. This automates it with plain `requests` (no headless browser needed,
which matters on a small EC2 box) by replaying Kite's own login API calls:
  1. POST /api/login          (user_id, password)              -> request_id
  2. POST /api/twofa          (user_id, request_id, TOTP code)  -> session cookies
  3. GET  /connect/login?api_key=...  (with those cookies)      -> redirect containing request_token
  4. Exchange request_token + api_secret for access_token via the official checksum scheme.

Requires KITE_USER_ID, KITE_PASSWORD, KITE_TOTP_SECRET in addition to the API
key/secret. Without those, callers should fall back to yfinance -- see price_fetch.py.
"""
import hashlib
import json
import os
import time
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pyotp
import requests

from common.utils import ROOT, get_logger

log = get_logger(__name__)

BASE = "https://kite.zerodha.com"
API_BASE = "https://api.kite.trade"


class KiteAuthError(RuntimeError):
    pass


def _env(name: str) -> str:
    val = os.environ.get(name)
    if not val:
        raise KiteAuthError(f"Missing required env var: {name}")
    return val


def login_and_get_request_token(api_key: str, redirect_url: str) -> str:
    user_id = _env("KITE_USER_ID")
    password = _env("KITE_PASSWORD")
    totp_secret = _env("KITE_TOTP_SECRET")

    session = requests.Session()

    r = session.post(f"{BASE}/api/login", data={"user_id": user_id, "password": password}, timeout=15)
    r.raise_for_status()
    payload = r.json()
    if payload.get("status") != "success":
        raise KiteAuthError(f"Login step failed: {payload}")
    request_id = payload["data"]["request_id"]

    totp = pyotp.TOTP(totp_secret).now()
    r = session.post(
        f"{BASE}/api/twofa",
        data={"user_id": user_id, "request_id": request_id, "twofa_value": totp, "twofa_type": "totp"},
        timeout=15,
    )
    r.raise_for_status()
    if r.json().get("status") != "success":
        raise KiteAuthError(f"2FA step failed: {r.json()}")

    # Manually step through redirects instead of letting requests follow them
    # all the way: the final hop goes to whatever redirect URL was registered
    # with the Kite app, which we don't control and may not be a live server
    # (e.g. https://127.0.0.1 or a placeholder) -- we only need to read the
    # Location header off that redirect, never actually connect to it.
    url = f"{BASE}/connect/login"
    params = {"api_key": api_key, "v": 3}
    for _ in range(10):  # generous cap on redirect chain length
        r = session.get(url, params=params, allow_redirects=False, timeout=15)
        params = None  # only the first request needs query params; Location is already a full URL
        if "request_token=" in r.headers.get("Location", ""):
            qs = parse_qs(urlparse(r.headers["Location"]).query)
            return qs["request_token"][0]
        if r.is_redirect or r.is_permanent_redirect:
            url = r.headers["Location"]
            continue
        # Not a redirect and no token -- likely landed on an HTML page (e.g.
        # the one-time "Authorize this app" consent screen not yet approved).
        raise KiteAuthError(
            f"No request_token found and response wasn't a redirect (status {r.status_code}, url: {r.url}). "
            "If you haven't approved this app yet, visit "
            f"{BASE}/connect/login?api_key={api_key}&v=3 in a browser and click Authorize once."
        )
    raise KiteAuthError("Redirect chain exceeded 10 hops without finding a request_token")


def generate_access_token(api_key: str, api_secret: str, request_token: str) -> str:
    checksum = hashlib.sha256((api_key + request_token + api_secret).encode()).hexdigest()
    r = requests.post(
        f"{API_BASE}/session/token",
        data={"api_key": api_key, "request_token": request_token, "checksum": checksum},
        timeout=15,
    )
    r.raise_for_status()
    data = r.json()
    if data.get("status") != "success":
        raise KiteAuthError(f"Token exchange failed: {data}")
    return data["data"]["access_token"]


def get_daily_access_token(cfg: dict, force_refresh: bool = False) -> str:
    """Returns a cached-for-today access token, or mints a new one. Kite tokens
    are valid until the next trading day's early-morning reset, so caching by
    calendar date is sufficient."""
    kcfg = cfg["kite"]
    token_path = ROOT / kcfg["token_cache_path"]
    today = time.strftime("%Y-%m-%d")

    if not force_refresh and token_path.exists():
        try:
            cached = json.loads(token_path.read_text())
            if cached.get("date") == today and cached.get("access_token"):
                return cached["access_token"]
        except (json.JSONDecodeError, OSError):
            pass

    api_key = _env(kcfg["api_key_env"])
    api_secret = _env(kcfg["api_secret_env"])

    log.info("Minting fresh Kite access token for %s", today)
    request_token = login_and_get_request_token(api_key, kcfg["redirect_url"])
    access_token = generate_access_token(api_key, api_secret, request_token)

    token_path.parent.mkdir(parents=True, exist_ok=True)
    token_path.write_text(json.dumps({"date": today, "access_token": access_token}))
    try:
        token_path.chmod(0o600)
    except OSError:
        pass
    return access_token
