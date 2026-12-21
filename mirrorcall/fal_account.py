"""Your fal.ai account: credit balance and what Full Look has spent.

fal.ai lets an app read two things (docs.fal.ai, Platform APIs):
- GET /v1/account/billing?expand=credits -> the credit balance (needs billing:usage:read).
- GET /v1/models/usage                    -> spend per day and per model (needs the BILLING preset).

A normal fal key (the "API" kind that runs Full Look) can NOT read these. So people make a second,
read-only key on fal.ai with the "Billing" preset. That key can read the balance and spend but can't
run models or spend money. If someone's Full Look key happens to be a full-access key, it works too.

The keys are never written to the log, never shown and never put in an error message.
The billing key is saved encrypted on this computer (same protection as the photos).
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

from . import __version__
from .paths import data_dir

log = logging.getLogger(__name__)

API_BASE = "https://api.fal.ai/v1"
BILLING_PAGE = "https://fal.ai/dashboard/billing"
KEYS_PAGE = "https://fal.ai/dashboard/keys"
BILLING_KEY_FILE = "fal_billing_key.bin"
USAGE_DAYS = 30
LOW_BALANCE_USD = 5.0            # under this, MirrorCall warns (about 4 minutes of Full Look)
FULL_LOOK_USD_PER_S = 0.02       # fal's price for Decart Lucy realtime (fal.ai model page)
TIMEOUT_S = 15
MAX_PAGES = 10


class FalAccountError(Exception):
    """kind: no_key | wrong_key | no_permission | rate_limited | server | network | bad_reply"""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


MESSAGES = {
    "wrong_key": "fal.ai did not accept this key. Check that you copied the whole key, or make a new one.",
    "no_permission": "This key can't read your balance. On fal.ai make a key with the 'Billing' preset "
                     "and paste it in the billing key box.",
    "rate_limited": "fal.ai asked MirrorCall to slow down. Try again in a minute.",
    "server": "fal.ai's account service had a problem. Try again in a few minutes.",
    "network": "Could not reach fal.ai. Check your internet and try again.",
    "bad_reply": "fal.ai sent an answer MirrorCall did not understand. Try again later.",
}


@dataclass
class Balance:
    amount: float
    currency: str


@dataclass
class UsageLine:
    model: str
    quantity: float
    unit: str
    cost: float


@dataclass
class Usage:
    days: int
    currency: str
    total: float
    per_day: List[Tuple[str, float]] = field(default_factory=list)     # ("2026-12-20", cost), newest first
    per_model: List[UsageLine] = field(default_factory=list)            # most spent first


@dataclass
class AccountReport:
    checked_at: float
    used_full_look_key: bool = False
    balance: Optional[Balance] = None
    balance_error: Optional[FalAccountError] = None
    usage: Optional[Usage] = None
    usage_error: Optional[FalAccountError] = None

    @property
    def low(self) -> bool:
        return self.balance is not None and self.balance.amount < LOW_BALANCE_USD

    @property
    def empty(self) -> bool:
        return self.balance is not None and self.balance.amount <= 0


def full_look_minutes_left(amount: float) -> int:
    return max(0, int(amount / (FULL_LOOK_USD_PER_S * 60)))


def money(amount: float, currency: str = "USD") -> str:
    if currency.upper() == "USD":
        return f"${amount:,.2f}"
    return f"{amount:,.2f} {currency.upper()}"


# ---------- the billing key (encrypted on this computer) ----------
def _billing_path(root: Optional[Path] = None) -> Path:
    return (root or data_dir()) / BILLING_KEY_FILE


def check_key_format(key: str) -> str:
    key = (key or "").strip()
    if not key or any(c.isspace() for c in key) or len(key) < 10:
        raise ValueError("This does not look like a fal.ai key.")
    return key


def save_billing_key(key: str, store=None, root: Optional[Path] = None) -> None:
    key = check_key_format(key)
    if store is None:
        from .secure_store import SecureStore
        store = SecureStore()
    store.write(_billing_path(root), key.encode())


def load_billing_key(store=None, root: Optional[Path] = None) -> Optional[str]:
    p = _billing_path(root)
    if not p.exists():
        return None
    try:
        if store is None:
            from .secure_store import SecureStore
            store = SecureStore()
        return store.read(p).decode().strip() or None
    except Exception:
        log.warning("fal billing key file could not be read")
        return None


def forget_billing_key(root: Optional[Path] = None) -> None:
    p = _billing_path(root)
    if p.exists():
        from .secure_store import secure_delete
        secure_delete(p)


# ---------- talking to fal.ai ----------
def _get(path: str, key: str, params: List[Tuple[str, str]]) -> dict:
    url = f"{API_BASE}{path}?{urllib.parse.urlencode(params)}"
    p = urllib.parse.urlparse(url)
    if p.scheme != "https" and p.hostname not in ("127.0.0.1", "localhost"):
        raise FalAccountError("network", MESSAGES["network"])
    req = urllib.request.Request(url, headers={"Authorization": f"Key {key}", "Accept": "application/json",
                                               "User-Agent": f"MirrorCall/{__version__}"})
    try:
        ctx = ssl.create_default_context() if p.scheme == "https" else None
        with urllib.request.urlopen(req, timeout=TIMEOUT_S, context=ctx) as r:
            body = r.read(2_000_000)
    except urllib.error.HTTPError as e:
        code = e.code
        kind = ("wrong_key" if code == 401 else "no_permission" if code == 403 else
                "rate_limited" if code == 429 else "server" if code >= 500 else "bad_reply")
        log.info("fal.ai %s answered HTTP %s", path, code)        # never the key or the URL's query
        raise FalAccountError(kind, MESSAGES[kind]) from None
    except (urllib.error.URLError, OSError, TimeoutError) as e:
        log.info("fal.ai %s unreachable: %s", path, type(e).__name__)
        raise FalAccountError("network", MESSAGES["network"]) from None
    try:
        d = json.loads(body.decode("utf-8"))
        if not isinstance(d, dict):
            raise ValueError
        return d
    except (ValueError, UnicodeDecodeError):
        raise FalAccountError("bad_reply", MESSAGES["bad_reply"]) from None


def _num(v) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError("not a number")
    return float(v)


def get_balance(key: str) -> Balance:
    d = _get("/account/billing", key, [("expand", "credits")])
    try:
        c = d["credits"]
        return Balance(_num(c["current_balance"]), str(c.get("currency") or "USD")[:8])
    except (KeyError, TypeError, ValueError):
        raise FalAccountError("bad_reply", MESSAGES["bad_reply"]) from None


def get_usage(key: str, days: int = USAGE_DAYS, now: Optional[dt.datetime] = None) -> Usage:
    now = now or dt.datetime.now(dt.timezone.utc)
    end = (now + dt.timedelta(days=1)).date()               # end is exclusive: include today
    start = end - dt.timedelta(days=days)
    base = [("start", start.isoformat()), ("end", end.isoformat()), ("timeframe", "day"),
            ("timezone", "UTC"), ("expand", "time_series"), ("expand", "summary"), ("limit", "100")]
    per_day: dict = {}
    per_model: dict = {}
    currency = "USD"
    cursor = None
    try:
        for _ in range(MAX_PAGES):
            d = _get("/models/usage", key, base + ([("cursor", cursor)] if cursor else []))
            for b in d.get("time_series") or []:
                day = str(b["bucket"])[:10]
                for r in b.get("results") or []:
                    per_day[day] = per_day.get(day, 0.0) + _num(r.get("cost_total", r.get("cost", 0)))
                    currency = str(r.get("currency") or currency)[:8]
            for r in d.get("summary") or []:
                k = (str(r.get("endpoint_id") or "?")[:120], str(r.get("unit") or "")[:40])
                q, c = per_model.get(k, (0.0, 0.0))
                per_model[k] = (q + _num(r.get("quantity", 0)), c + _num(r.get("cost_total", r.get("cost", 0))))
                currency = str(r.get("currency") or currency)[:8]
            cursor = d.get("next_cursor")
            if not cursor or not d.get("has_more", True):
                break
    except (KeyError, TypeError, ValueError):
        raise FalAccountError("bad_reply", MESSAGES["bad_reply"]) from None
    lines = sorted((UsageLine(m, q, u, c) for (m, u), (q, c) in per_model.items()), key=lambda x: -x.cost)
    total = sum(per_day.values()) if per_day else sum(x.cost for x in lines)
    days_list = sorted(((k, v) for k, v in per_day.items() if v > 0), reverse=True)
    return Usage(days, currency, round(total, 4), days_list, lines)


def check_account(full_look_key: Optional[str], billing_key: Optional[str],
                  days: int = USAGE_DAYS, with_usage: bool = True) -> AccountReport:
    """Read balance and spend. Uses the billing key if there is one, else tries the Full Look key."""
    rep = AccountReport(checked_at=time.time())
    key = billing_key or full_look_key
    rep.used_full_look_key = billing_key is None and full_look_key is not None
    if not key:
        rep.balance_error = FalAccountError("no_key", "Add your fal.ai key to see your balance.")
        return rep
    try:
        rep.balance = get_balance(key)
    except FalAccountError as e:
        rep.balance_error = e
    if rep.balance_error is not None and rep.balance_error.kind == "wrong_key":
        rep.usage_error = rep.balance_error                 # same key, same answer: don't ask twice
        return _remember(rep)
    if not with_usage:
        return _remember(rep)
    try:
        rep.usage = get_usage(key, days)
    except FalAccountError as e:
        rep.usage_error = e
    return _remember(rep)


# The newest answer, shared by the Upgrades page and the Live Session page.
last_report: Optional[AccountReport] = None


def _remember(rep: AccountReport) -> AccountReport:
    global last_report
    if last_report is not None and rep.usage is None and rep.usage_error is None:
        rep.usage = last_report.usage                       # a balance-only check keeps the spend we had
    last_report = rep
    return rep


def forget_report() -> None:
    global last_report
    last_report = None


class BackgroundCheck:
    """Runs check_account in a thread; the UI polls .result (None until done)."""

    def __init__(self, full_look_key: Optional[str], billing_key: Optional[str], days: int = USAGE_DAYS,
                 with_usage: bool = True):
        self.result: Optional[AccountReport] = None
        self._t = threading.Thread(target=self._run, args=(full_look_key, billing_key, days, with_usage),
                                   daemon=True)
        self._t.start()

    def _run(self, a, b, days, with_usage):
        try:
            self.result = check_account(a, b, days, with_usage)
        except Exception:
            log.exception("fal account check failed")
            r = AccountReport(checked_at=time.time())
            r.balance_error = r.usage_error = FalAccountError("bad_reply", MESSAGES["bad_reply"])
            self.result = r

    @property
    def done(self) -> bool:
        return self.result is not None
