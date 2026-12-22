"""Keys, choices and photo consents for the AI avatar engines, kept encrypted on this computer.

- API keys are encrypted with the app's key, which Windows protects with DPAPI (only your Windows user on
  this PC can read it). They are never written to the log, never shown in full, and never part of the
  installer: the installer contains no keys at all, each person adds their own.
- Each provider has its own keys, so one can be added, changed or removed without touching the others.
- Consent: before a photo is sent to a provider, the person must agree for THAT provider and THAT photo.
- Remote avatars: Anam and D-ID keep an avatar made from the photo. Its id is kept here so the
  "Delete from provider" button can remove it.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

from ..paths import data_dir
from ..secure_store import SecureStore, secure_delete

KEYS_FILE = "avatar_keys.enc"
STATE_FILE = "avatar_state.enc"
_lock = threading.Lock()


def _dir(root: Optional[Path] = None) -> Path:
    p = (root or data_dir()) / "avatar_engines"
    p.mkdir(parents=True, exist_ok=True)
    return p


class _Enc:
    """A small encrypted JSON file."""

    def __init__(self, name: str, root: Optional[Path] = None, store: Optional[SecureStore] = None):
        self.path = _dir(root) / name
        self.store = store or SecureStore()

    def read(self) -> dict:
        if not self.path.exists():
            return {}
        try:
            d = json.loads(self.store.read(self.path))
            return d if isinstance(d, dict) else {}
        except Exception:
            return {}

    def write(self, d: dict) -> None:
        self.store.write(self.path, json.dumps(d).encode("utf-8"))


class Credentials:
    """Per-provider API keys: {provider_id: {field_name: value}}."""

    def __init__(self, root: Optional[Path] = None, store: Optional[SecureStore] = None):
        self._f = _Enc(KEYS_FILE, root, store)

    def get(self, provider: str) -> Dict[str, str]:
        with _lock:
            return dict(self._f.read().get(provider, {}))

    def save(self, provider: str, values: Dict[str, str]) -> None:
        """Save the boxes that were filled in. An empty box keeps the saved value (so a key does not
        have to be typed again to change another field)."""
        clean = {}
        for k, v in (values or {}).items():
            v = (v or "").strip()
            if any(c in v for c in "\r\n\t"):
                raise ValueError("A key cannot contain line breaks or tabs.")
            if v:
                clean[k] = v
        with _lock:
            d = self._f.read()
            cur = dict(d.get(provider, {}))
            cur.update(clean)
            d[provider] = cur
            self._f.write(d)

    def forget(self, provider: str) -> None:
        with _lock:
            d = self._f.read()
            d.pop(provider, None)
            self._f.write(d)

    def has_any(self, provider: str) -> bool:
        return bool(self.get(provider))


def masked(value: str) -> str:
    """What the page shows for a saved key: never the key itself."""
    v = (value or "").strip()
    if not v:
        return ""
    return "saved (ends ..." + v[-4:] + ")" if len(v) >= 12 else "saved"


class AvatarState:
    """Choices (active engine, per-provider options), photo consents and remote avatar ids."""

    def __init__(self, root: Optional[Path] = None, store: Optional[SecureStore] = None):
        self._f = _Enc(STATE_FILE, root, store)

    def _get(self) -> dict:
        d = self._f.read()
        d.setdefault("consents", {})
        d.setdefault("remote", {})
        d.setdefault("options", {})
        d.setdefault("tests", {})
        return d

    def _update(self, fn) -> None:
        with _lock:
            d = self._get()
            fn(d)
            self._f.write(d)

    # active engine (only ever set after its connection test passed)
    @property
    def active(self) -> Optional[str]:
        return self._get().get("active")

    def set_active(self, provider: Optional[str]) -> None:
        self._update(lambda d: d.__setitem__("active", provider))

    # connection test results (status shown on the page)
    def test_result(self, provider: str) -> Optional[dict]:
        return self._get()["tests"].get(provider)

    def save_test(self, provider: str, ok: bool, message: str) -> None:
        self._update(lambda d: d["tests"].__setitem__(provider, {"ok": bool(ok), "message": message,
                                                                 "when": time.time()}))

    def clear_test(self, provider: str) -> None:
        self._update(lambda d: d["tests"].pop(provider, None))

    # per-provider options (voice, mode...) - not secret
    def options(self, provider: str) -> dict:
        return dict(self._get()["options"].get(provider, {}))

    def set_option(self, provider: str, key: str, value) -> None:
        self._update(lambda d: d["options"].setdefault(provider, {}).__setitem__(key, value))

    # consent: this photo may be sent to this provider
    def has_consent(self, provider: str, pid: str) -> bool:
        return pid in self._get()["consents"].get(provider, {})

    def give_consent(self, provider: str, pid: str, name: str) -> None:
        self._update(lambda d: d["consents"].setdefault(provider, {}).__setitem__(
            pid, {"by": name, "when": time.time()}))

    def withdraw_consent(self, provider: str, pid: str) -> None:
        self._update(lambda d: d["consents"].get(provider, {}).pop(pid, None))

    # remote avatar made from a photo (to reuse it and to delete it later)
    def remote_id(self, provider: str, pid: str) -> Optional[str]:
        return self._get()["remote"].get(provider, {}).get(pid)

    def set_remote_id(self, provider: str, pid: str, rid: Optional[str]) -> None:
        def fn(d):
            m = d["remote"].setdefault(provider, {})
            if rid:
                m[pid] = rid
            else:
                m.pop(pid, None)
        self._update(fn)

    def remote_ids(self, provider: str) -> Dict[str, str]:
        return dict(self._get()["remote"].get(provider, {}))


class RemoteAvatars:
    """What an adapter sees: remote avatar ids for its own provider only."""

    def __init__(self, state: AvatarState, provider: str):
        self.state, self.provider = state, provider

    def get(self, pid: str) -> Optional[str]:
        return self.state.remote_id(self.provider, pid)

    def set(self, pid: str, rid: Optional[str]) -> None:
        self.state.set_remote_id(self.provider, pid, rid)


def wipe_all(root: Optional[Path] = None) -> List[str]:
    """Delete the local key and state files (used by Settings > delete everything)."""
    gone = []
    for name in (KEYS_FILE, STATE_FILE):
        p = _dir(root) / name
        if p.exists():
            secure_delete(p)
            gone.append(name)
    return gone
