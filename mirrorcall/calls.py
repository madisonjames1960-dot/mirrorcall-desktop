"""Start-call helper: talks to your MirrorCall Calls server (e.g. https://mirrorcall.site).

One click in the app: create an invite link on the server, copy it, and open the host
page already attached to that call. Uses only the Python standard library.
"""
from __future__ import annotations

import json
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Optional

from .paths import data_dir
from .secure_store import SecureStore, secure_delete

KEY_FILE = "call_host_key.enc"


class CallError(RuntimeError):
    """Plain-language problem creating a call."""


def clean_server(url: str) -> str:
    url = (url or "").strip().rstrip("/")
    if not url:
        raise CallError("Set your call server address in Settings (for example https://mirrorcall.site).")
    if "://" not in url:
        url = "https://" + url
    p = urllib.parse.urlparse(url)
    local = p.hostname in ("localhost", "127.0.0.1")
    if p.scheme != "https" and not (p.scheme == "http" and local):
        raise CallError("The call server address must start with https://")
    if not p.hostname or not (local or "." in p.hostname):
        raise CallError("The call server address looks wrong (for example https://mirrorcall.site).")
    return f"{p.scheme}://{p.netloc}"


# ---------- host key, encrypted on this computer ----------
def _key_path(root: Optional[Path] = None) -> Path:
    return (root or data_dir()) / KEY_FILE


def save_host_key(key: str, store: Optional[SecureStore] = None, root: Optional[Path] = None) -> None:
    key = (key or "").strip()
    if len(key) < 16:
        raise CallError("That host key is too short. Copy the whole key.")
    (store or SecureStore()).write(_key_path(root), key.encode())


def load_host_key(store: Optional[SecureStore] = None, root: Optional[Path] = None) -> Optional[str]:
    p = _key_path(root)
    if not p.exists():
        return None
    try:
        return (store or SecureStore()).read(p).decode().strip() or None
    except Exception:
        return None


def forget_host_key(root: Optional[Path] = None) -> None:
    p = _key_path(root)
    if p.exists():
        secure_delete(p)


# ---------- talking to the server ----------
def create_room(server: str, key: str, name: str, tag: str, wait_s: float = 90.0) -> dict:
    """Create an invite. Keeps trying while a free server wakes up (can take ~50 s)."""
    server = clean_server(server)
    body = json.dumps({"name": name, "tag": tag}).encode()
    deadline = time.monotonic() + wait_s
    ctx = ssl.create_default_context()
    last = "no answer"
    while True:
        req = urllib.request.Request(f"{server}/api/rooms", data=body, method="POST",
                                     headers={"Content-Type": "application/json", "X-Host-Key": key,
                                              "User-Agent": "MirrorCall-desktop"})
        try:
            with urllib.request.urlopen(req, timeout=30, context=ctx if server.startswith("https") else None) as r:
                data = json.loads(r.read().decode())
                if not {"room", "hostToken", "joinPath"} <= set(data):
                    raise CallError("The call server gave an unexpected answer.")
                return data
        except urllib.error.HTTPError as e:
            if e.code == 403:
                raise CallError("The call server refused your host key. Check it in Settings.") from None
            if e.code == 429:
                raise CallError("Too many calls were created in the last hour. Wait a little.") from None
            last = f"HTTP {e.code}"
            if e.code < 500:
                raise CallError(f"The call server said: {last}") from None
        except CallError:
            raise
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
            last = str(getattr(e, "reason", e))
        if time.monotonic() >= deadline:
            raise CallError(f"Could not reach the call server ({last}). Check your internet.")
        time.sleep(3)


def invite_url(server: str, room: dict) -> str:
    return clean_server(server) + room["joinPath"]


def host_page_url(server: str, key: str, room: dict, name: str, tag: str) -> str:
    """Host page that attaches itself to this call. Secrets go in the #fragment,
    which browsers never send to any server."""
    frag = urllib.parse.urlencode({"key": key, "room": room["room"], "token": room["hostToken"],
                                   "name": name, "tag": tag, "auto": "1"})
    return f"{clean_server(server)}/host#{frag}"


def invite_message(url: str) -> str:
    return f"You're invited to a video call 📞\nTap to join: {url}"


def whatsapp_url(url: str) -> str:
    return "https://wa.me/?text=" + urllib.parse.quote(invite_message(url))
