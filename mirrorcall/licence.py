"""Licence keys: MirrorCall only runs with a key the seller made for this one computer.

How it works
- This computer has a "computer code", made from Windows' own machine ID (it never changes,
  and it is the same for every Windows user on that PC).
- The customer sends the code to the seller. On his private Key Maker page the seller types the
  customer's name, the code and how long the key lasts. The page signs this with the seller's secret
  signing key (Ed25519). Only the seller's server holds that secret, so nobody else can make a key.
- MirrorCall checks the signature with the public half built in below, checks the computer code
  matches this computer and that the end date has not passed. A key copied to another PC fails.
- When online, MirrorCall asks the seller's server whether the key was switched off (blocked)
  and what today's date is. If the server is asleep or the PC is offline, MirrorCall keeps working.

Key format:  MCK1.<payload, base64url>.<Ed25519 signature, base64url>
payload = {"v":1, "i": key id, "n": customer name, "m": computer code, "e": end time (0 = no end),
           "t": time made}
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import math
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from .paths import data_dir

log = logging.getLogger(__name__)

PREFIX = "MCK1"
# Public half of the seller's signing key. Only the matching secret half (kept on the seller's
# call server, never in this code) can make keys this copy of MirrorCall accepts.
PUBLIC_KEY_B64 = "7F3rzT7fBm4DCXOnVuASyTX2ZBtQvK5G5vEWrHSRa5c="
LICENCE_SERVER = "https://mirrorcall.site"        # the seller's server: block list + today's date
WHATSAPP_NUMBER = "2348144688722"                 # where customers send their computer code
STATE_FILE = "licence.json"
CHECK_TIMEOUT_S = 75                              # a free server can take about a minute to wake
CLOCK_SLACK_S = 2 * 86400                         # how far back the PC clock may go before we ask
_CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # no 0/O, 1/I: easy to read out
_CODE_LEN = 16


# ---------- this computer ----------
def _windows_machine_guid() -> Optional[str]:
    try:
        import winreg  # type: ignore
        flags = winreg.KEY_READ | getattr(winreg, "KEY_WOW64_64KEY", 0)
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography", 0, flags) as k:
            return str(winreg.QueryValueEx(k, "MachineGuid")[0]).strip() or None
    except Exception:
        return None


def _raw_machine_id() -> str:
    if sys.platform == "win32":
        g = _windows_machine_guid()
        if g:
            return "win:" + g.lower()
    for p in ("/etc/machine-id", "/var/lib/dbus/machine-id"):
        try:
            v = Path(p).read_text(encoding="utf-8").strip()
            if v:
                return "unix:" + v
        except Exception:
            pass
    import uuid
    return "node:%012x" % uuid.getnode()


def _to_code(raw: str) -> str:
    digest = hashlib.sha256(f"mirrorcall-licence-v1|{raw}".encode()).digest()
    n = int.from_bytes(digest, "big")
    chars = []
    for _ in range(_CODE_LEN):
        n, r = divmod(n, len(_CODE_ALPHABET))
        chars.append(_CODE_ALPHABET[r])
    return "".join(chars)


def computer_code() -> str:
    """This computer's code, shown as XXXX-XXXX-XXXX-XXXX."""
    c = _to_code(_raw_machine_id())
    return "-".join(c[i:i + 4] for i in range(0, _CODE_LEN, 4))


def clean_code(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", (text or "").upper())


# ---------- keys ----------
def _unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


@dataclass
class Licence:
    key_id: str
    name: str
    code: str          # computer code, without dashes
    ends: int          # unix time, 0 = no end
    made: int

    def days_left(self, now: float) -> Optional[int]:
        if not self.ends:
            return None
        return max(0, math.ceil((self.ends - now) / 86400))

    def ends_text(self) -> str:
        return "no end date" if not self.ends else time.strftime("%d %b %Y", time.localtime(self.ends))


class LicenceError(ValueError):
    """A plain-words reason the key can't be used."""


def _public_key(b64: Optional[str] = None) -> Optional[Ed25519PublicKey]:
    try:
        raw = _unb64(b64 or PUBLIC_KEY_B64)
        return Ed25519PublicKey.from_public_bytes(raw) if len(raw) == 32 else None
    except Exception:
        return None


def read_key(key: str, public_b64: Optional[str] = None) -> Licence:
    """Check the signature and read the key. Doesn't look at the computer or the date."""
    key = "".join((key or "").split())               # WhatsApp can add spaces or line breaks
    parts = key.split(".")
    if len(parts) != 3 or parts[0] != PREFIX:
        raise LicenceError("This is not a MirrorCall key. Copy the whole key, starting with MCK1.")
    pub = _public_key(public_b64)
    if pub is None:
        raise LicenceError("This copy of MirrorCall has no key checker built in. Ask for a new installer.")
    try:
        pub.verify(_unb64(parts[2]), f"{PREFIX}.{parts[1]}".encode())
        d = json.loads(_unb64(parts[1]))
        if d.get("v") != 1:
            raise ValueError
        return Licence(key_id=str(d["i"]), name=str(d.get("n", "")), code=clean_code(d["m"]),
                       ends=int(d.get("e") or 0), made=int(d.get("t") or 0))
    except (InvalidSignature, ValueError, KeyError, TypeError):
        raise LicenceError("This key is not valid. Copy the whole key again, or ask for a new one.") from None


def check_key(key: str, now: Optional[float] = None, code: Optional[str] = None,
              public_b64: Optional[str] = None, blocked: tuple = ()) -> Licence:
    lic = read_key(key, public_b64)
    if lic.code != clean_code(code or computer_code()):
        raise LicenceError("This key was made for another computer. Send your computer code to get "
                           "a key for this one.")
    if lic.key_id in blocked:
        raise LicenceError("This key was switched off. Contact your MirrorCall seller.")
    now = time.time() if now is None else now
    if lic.ends and now > lic.ends:
        raise LicenceError(f"This key ended on {lic.ends_text()}. Ask for a new key.")
    return lic


# ---------- saved state ----------
def _state_path(root: Optional[Path] = None) -> Path:
    return (root or data_dir()) / STATE_FILE


def load_state(root: Optional[Path] = None) -> dict:
    try:
        d = json.loads(_state_path(root).read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def save_state(d: dict, root: Optional[Path] = None) -> None:
    p = _state_path(root)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d), encoding="utf-8")
    tmp.replace(p)


def best_now(state: dict, now: Optional[float] = None) -> float:
    """Today's time we trust most: the PC clock, but never earlier than a time we already saw."""
    now = time.time() if now is None else now
    return max(now, float(state.get("last_seen") or 0))


def clock_moved_back(state: dict, now: Optional[float] = None) -> bool:
    now = time.time() if now is None else now
    return now < float(state.get("last_seen") or 0) - CLOCK_SLACK_S


def current(root: Optional[Path] = None, now: Optional[float] = None,
            public_b64: Optional[str] = None, code: Optional[str] = None) -> Licence:
    """The saved key, checked. Raises LicenceError with the reason if MirrorCall shouldn't run."""
    st = load_state(root)
    key = st.get("key")
    if not key:
        raise LicenceError("")                       # no key yet: just show the Activate screen
    if clock_moved_back(st, now):
        raise LicenceError("Your computer's date looks wrong. Set the right date and time in "
                           "Windows, then open MirrorCall again.")
    return check_key(key, now=best_now(st, now), code=code, public_b64=public_b64,
                     blocked=tuple(st.get("blocked") or ()))


def activate(key: str, root: Optional[Path] = None, now: Optional[float] = None,
             public_b64: Optional[str] = None, code: Optional[str] = None) -> Licence:
    st = load_state(root)
    key = "".join((key or "").split())
    lic = check_key(key, now=best_now(st, now), code=code, public_b64=public_b64,
                    blocked=tuple(st.get("blocked") or ()))
    st["key"] = key
    st["last_seen"] = max(float(st.get("last_seen") or 0), time.time() if now is None else now)
    save_state(st, root)
    return lic


def forget(root: Optional[Path] = None) -> None:
    st = load_state(root)
    st.pop("key", None)
    save_state(st, root)


# ---------- online check (block list + today's date) ----------
def ask_server(key_id: str, server: str = LICENCE_SERVER, timeout: float = CHECK_TIMEOUT_S) -> Optional[dict]:
    """Returns {'blocked': bool, 'time': unix} or None if the server can't be reached."""
    url = f"{server.rstrip('/')}/api/licence/check?id={urllib.request.quote(key_id)}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "MirrorCall"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read(4096).decode())
        return {"blocked": bool(d.get("blocked")), "time": float(d.get("time") or 0)}
    except (urllib.error.URLError, OSError, ValueError, TypeError):
        return None


def apply_server_answer(lic: Licence, answer: Optional[dict], root: Optional[Path] = None,
                        now: Optional[float] = None) -> Optional[str]:
    """Save what the server said. Returns a reason to stop MirrorCall, or None to keep going."""
    if not answer:
        return None                                  # offline / server asleep: keep working
    st = load_state(root)
    now = time.time() if now is None else now
    server_now = answer.get("time") or 0
    st["last_seen"] = max(float(st.get("last_seen") or 0), now, server_now)
    reason = None
    if answer.get("blocked"):
        blocked = list(st.get("blocked") or [])
        if lic.key_id not in blocked:
            blocked.append(lic.key_id)
        st["blocked"] = blocked
        reason = "This key was switched off. Contact your MirrorCall seller."
    elif lic.ends and server_now > lic.ends:
        reason = f"This key ended on {lic.ends_text()}. Ask for a new key."
    save_state(st, root)
    return reason


def check_online_in_background(lic: Licence, on_stop: Callable[[str], None],
                               ask: Callable[[str], Optional[dict]] = ask_server,
                               root: Optional[Path] = None) -> threading.Thread:
    """Ask the seller's server without holding up the app. on_stop(reason) runs (in this
    background thread) only if the key must stop."""
    def work():
        try:
            reason = apply_server_answer(lic, ask(lic.key_id), root)
        except Exception:
            log.exception("licence check failed")
            return
        if reason:
            on_stop(reason)
    t = threading.Thread(target=work, name="licence-check", daemon=True)
    t.start()
    return t


def whatsapp_link(code: str) -> str:
    text = f"Hello, please make my MirrorCall key. My computer code is {code}"
    return f"https://wa.me/{WHATSAPP_NUMBER}?text={urllib.request.quote(text)}"
