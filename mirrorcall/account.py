"""Sign in with your mirrorcall.site account (the same email and password as the website).

How it works
- The owner approves (or pauses) accounts on the website's owner page. MirrorCall opens for an
  approved account; an old MirrorCall key (licence.py) keeps working too.
- Signing in gives this app its own token (not the password). It is kept encrypted on this computer
  (Windows DPAPI via SecureStore) and lasts 90 days, or until the owner pauses the account or resets
  its password.
- Full Look on "MirrorCall minutes" asks the website for a short-lived Xmax key for one session, then
  keeps the website told every 10 seconds, exactly like the studio on mirrorcall.site. Minutes come off
  the same balance as on the website.
- When the website can't be reached, an account checked in the last OFFLINE_DAYS days still opens.
"""
from __future__ import annotations

import json
import logging
import os
import platform
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from .paths import data_dir

log = logging.getLogger(__name__)

SITE = "https://mirrorcall.site"
TOKEN_FILE = "account_token.bin"        # encrypted
STATE_FILE = "account.json"             # name, email, status, minutes, last check (not secret)
TIMEOUT_S = 25
OFFLINE_DAYS = 3
BEAT_S = 10
SIGNUP_URL = SITE + "/signup"


def site() -> str:
    return (os.environ.get("MIRRORCALL_SITE") or SITE).rstrip("/")


class AccountError(Exception):
    """Something the person should read. signed_out=True means the token no longer works."""

    def __init__(self, message: str, status: int = 0, signed_out: bool = False, busy: bool = False):
        super().__init__(message)
        self.status, self.signed_out, self.busy = status, signed_out, busy


class NoAnswer(AccountError):
    """The website didn't answer (offline, or the server is starting)."""


@dataclass
class User:
    email: str
    name: str
    status: str            # pending / approved / blocked
    balance_seconds: int
    role: str = "customer"

    @classmethod
    def from_json(cls, d: dict) -> "User":
        return cls(email=str(d.get("email") or ""), name=str(d.get("name") or ""),
                   status=str(d.get("status") or ""), balance_seconds=int(d.get("balanceSeconds") or 0),
                   role=str(d.get("role") or "customer"))

    @property
    def approved(self) -> bool:
        return self.status == "approved"

    def why_not(self) -> str:
        if self.status == "pending":
            return "Your account is waiting for the owner's approval. You'll be able to open MirrorCall once it's approved."
        if self.status == "blocked":
            return "Your account is paused. Please message the owner."
        return ""


def minutes_text(seconds: int) -> str:
    seconds = max(0, int(seconds))
    m, s = divmod(seconds, 60)
    if m and s:
        return f"{m} min {s} s"
    return f"{m} min" if m else f"{s} s"


# ---------- talking to the website ----------
def _request(path: str, body: Optional[dict] = None, token: Optional[str] = None,
             timeout: float = TIMEOUT_S) -> dict:
    url = site() + path
    headers = {"X-MirrorCall-App": "1", "User-Agent": "MirrorCall", "Accept": "application/json"}
    data = None
    if token:
        headers["Authorization"] = "Bearer " + token
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read(65536)
            status = r.status
    except urllib.error.HTTPError as e:
        raw, status = e.read(65536), e.code
    except (urllib.error.URLError, OSError, TimeoutError) as e:
        raise NoAnswer("MirrorCall couldn't reach mirrorcall.site. Check your internet and try again.") from e
    try:
        j = json.loads(raw.decode("utf-8") or "{}")
    except (ValueError, UnicodeDecodeError):
        if status >= 500:
            raise NoAnswer("mirrorcall.site is busy. Please try again in a minute.")
        raise AccountError("mirrorcall.site sent an answer MirrorCall doesn't understand.", status)
    if not isinstance(j, dict):
        j = {}
    if status >= 500 and not j.get("error"):
        raise NoAnswer("mirrorcall.site is busy. Please try again in a minute.")
    if not j.get("ok"):
        msg = str(j.get("error") or "Something went wrong. Please try again.")[:300]
        raise AccountError(msg, status, signed_out=status == 401, busy=bool(j.get("busy")))
    j["_status"] = status
    return j


# ---------- what is saved on this computer ----------
def _token_path(root: Optional[Path] = None) -> Path:
    return (root or data_dir()) / TOKEN_FILE


def _state_path(root: Optional[Path] = None) -> Path:
    return (root or data_dir()) / STATE_FILE


def _store():
    from .secure_store import SecureStore
    return SecureStore()


def load_token(root: Optional[Path] = None) -> Optional[str]:
    env = os.environ.get("MIRRORCALL_ACCOUNT_TOKEN", "").strip()
    if env:
        return env
    p = _token_path(root)
    if not p.exists():
        return None
    try:
        t = _store().read(p).decode().strip()
    except Exception:
        log.warning("saved sign-in could not be read")
        return None
    return t if t.startswith("mca_") else None


def _save_token(token: str, root: Optional[Path] = None) -> None:
    _store().write(_token_path(root), token.encode())


def load_state(root: Optional[Path] = None) -> dict:
    try:
        d = json.loads(_state_path(root).read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_state(d: dict, root: Optional[Path] = None) -> None:
    p = _state_path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d), encoding="utf-8")


def _remember(user: User, root: Optional[Path] = None) -> None:
    st = load_state(root)
    st.update({"email": user.email, "name": user.name, "status": user.status, "balance": user.balance_seconds,
               "role": user.role, "checked_at": time.time()})
    _save_state(st, root)


def cached_user(root: Optional[Path] = None) -> Optional[User]:
    st = load_state(root)
    if not st.get("email"):
        return None
    return User(email=st["email"], name=st.get("name", ""), status=st.get("status", ""),
                balance_seconds=int(st.get("balance") or 0), role=st.get("role", "customer"))


def signed_in(root: Optional[Path] = None) -> bool:
    return load_token(root) is not None


def device_name() -> str:
    try:
        n = platform.node() or "Windows"
    except Exception:
        n = "Windows"
    return f"{n} (Windows {platform.release()})"[:60]


def sign_in(email: str, password: str, root: Optional[Path] = None) -> User:
    email = (email or "").strip()
    if not email or not password:
        raise AccountError("Please enter your email and password.")
    j = _request("/api/auth", {"action": "appLogin", "email": email, "password": password, "device": device_name()})
    token = str(j.get("token") or "")
    if not token.startswith("mca_"):
        raise AccountError("mirrorcall.site didn't send a sign-in. Please try again.")
    _save_token(token, root)
    user = User.from_json(j.get("user") or {})
    _remember(user, root)
    return user


def sign_out(root: Optional[Path] = None, tell_site: bool = True) -> None:
    token = load_token(root)
    if token and tell_site:
        try:
            _request("/api/auth", {"action": "appLogout"}, token=token, timeout=10)
        except AccountError:
            pass
    from .secure_store import secure_delete
    secure_delete(_token_path(root))
    st = load_state(root)
    for k in ("status", "balance", "checked_at"):
        st.pop(k, None)
    _save_state(st, root)


def me(root: Optional[Path] = None, timeout: float = TIMEOUT_S) -> User:
    """The account as the website sees it now. AccountError(signed_out=True) if the sign-in no longer works."""
    token = load_token(root)
    if not token:
        raise AccountError("Please sign in.", signed_out=True)
    j = _request("/api/auth?action=me", token=token, timeout=timeout)
    if not j.get("user"):
        sign_out(root, tell_site=False)
        raise AccountError("You were signed out. Please sign in again.", signed_out=True)
    user = User.from_json(j["user"])
    _remember(user, root)
    return user


def check_access(root: Optional[Path] = None, timeout: float = TIMEOUT_S,
                 now: Optional[float] = None) -> User:
    """The approved account, or AccountError with what to tell the person. Offline: a recent check still counts."""
    try:
        user = me(root, timeout)
    except NoAnswer:
        st = load_state(root)
        now = time.time() if now is None else now
        last = float(st.get("checked_at") or 0)
        cached = cached_user(root)
        if cached and cached.approved and 0 <= now - last <= OFFLINE_DAYS * 86400:
            return cached
        raise
    if not user.approved:
        raise AccountError(user.why_not(), 403)
    return user


def watch_in_background(on_stop: Callable[[str], None], every_s: float = 1800.0,
                        check: Callable[[], User] = check_access) -> threading.Thread:
    """Checks now and then that the account is still approved; on_stop(reason) runs (in this thread) if not."""
    stop_evt = threading.Event()

    def work():
        while not stop_evt.wait(every_s):
            try:
                check()
            except NoAnswer:
                continue
            except AccountError as e:
                on_stop(str(e) or "Your account can't use MirrorCall right now.")
                return
            except Exception:
                log.exception("account check failed")
    t = threading.Thread(target=work, name="account-check", daemon=True)
    t.stop_event = stop_evt  # type: ignore[attr-defined]
    t.start()
    return t


# ---------- Full Look sessions on the account's minutes ----------
CONSENT_TEXT = ("I confirm that I am the person in this photo, or I have their written permission. I will keep the "
                "small tag on the video, and never use this look to deceive or impersonate anyone.")


class StudioSession:
    """One Full Look session paid from the account's minutes (the website's /api/studio)."""

    def __init__(self, token: Optional[str] = None, root: Optional[Path] = None):
        self.token = token or load_token(root)
        if not self.token:
            raise AccountError("Sign in with your MirrorCall account first (Settings).", signed_out=True)
        self.root = root
        self.session_id = ""
        self.temp_key = ""
        self.model = ""
        self.balance = 0

    def start(self) -> None:
        try:
            j = _request("/api/studio", {"action": "start", "consent": True}, token=self.token)
        except AccountError as e:
            if not e.busy:
                raise
            # The same account is live in a browser or on another PC: this start is the newer choice.
            log.info("account was live elsewhere; taking over")
            j = _request("/api/studio", {"action": "start", "consent": True, "takeover": True}, token=self.token)
        self.session_id = str(j.get("sessionId") or "")
        self.temp_key = str(j.get("temporaryApiKey") or "")
        self.model = str(j.get("model") or "x2.2")
        self.balance = int(j.get("balanceSeconds") or 0)
        if not self.session_id or not self.temp_key.startswith("tk-"):
            raise AccountError("mirrorcall.site didn't start a session. Please try again.")

    def beat(self) -> Optional[str]:
        """Keeps the session counted. Returns a reason to stop, or None to keep going."""
        if not self.session_id:
            return "This session was ended."
        try:
            j = _request("/api/studio", {"action": "beat", "sessionId": self.session_id}, token=self.token, timeout=15)
        except NoAnswer:
            return None                      # a missed keep-alive is fine; the next one catches up
        except AccountError as e:
            if e.status in (401, 403):
                return str(e) if e.status == 403 else "You were signed out. Please sign in again in Settings."
            return None
        self.balance = int(j.get("balanceSeconds") or 0)
        if j.get("stop"):
            if j.get("reason") == "minutes":
                return "Your minutes have run out. Message the owner to buy more."
            return "This Full Look session was ended."
        return None

    def stop(self) -> int:
        """Ends the session; returns the seconds it used (0 if unknown)."""
        if not self.session_id:
            return 0
        sid, self.session_id = self.session_id, ""
        try:
            j = _request("/api/studio", {"action": "stop", "sessionId": sid}, token=self.token, timeout=15)
        except AccountError:
            return 0
        self.balance = int(j.get("balanceSeconds") or self.balance)
        try:
            st = load_state(self.root)
            st["balance"] = self.balance
            _save_state(st, self.root)
        except OSError:
            pass
        return int(j.get("usedSeconds") or 0)
