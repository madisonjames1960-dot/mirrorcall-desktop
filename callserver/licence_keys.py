"""MirrorCall licence keys, seller side: the private Key Maker page and the block list check.

Render environment settings (all secret, set only by the seller):
- MIRRORCALL_LICENCE_SIGNING_KEY  the secret half of the signing key (base64url, 32 bytes).
                                  Only this server has it, so only this server can make keys.
- MIRRORCALL_LICENCE_PASSWORD     the password for the Key Maker page (12+ characters).
                                  Separate from the host key, because customers may hold the host key.
- MIRRORCALL_BLOCKED_KEYS         key ids to switch off, separated by commas (e.g. K7F3A9Q2, KD82M4XP).

Key format (must match mirrorcall/licence.py):  MCK1.<payload b64url>.<Ed25519 signature b64url>
"""
from __future__ import annotations

import base64
import hmac
import json
import logging
import os
import re
import secrets
import time

from aiohttp import web
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

log = logging.getLogger("mirrorcall.keys")

PREFIX = "MCK1"
CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
CODE_LEN = 16
LENGTHS = {"30": 30, "90": 90, "365": 365, "0": 0}   # days; 0 = no end date
FAILS_PER_HOUR = 8                                   # wrong passwords allowed per address per hour
MIN_PASSWORD = 12


def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).decode().rstrip("=")


def _unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def clean_code(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(text or "").upper())


def clean_name(text) -> str:
    return " ".join("".join(ch for ch in str(text or "") if ch.isprintable()).split())[:60]


def signing_key_from_b64(b64: str) -> Ed25519PrivateKey:
    raw = _unb64(b64.strip())
    if len(raw) != 32:
        raise ValueError("signing key must be 32 bytes")
    return Ed25519PrivateKey.from_private_bytes(raw)


def new_key_id() -> str:
    return "K" + "".join(secrets.choice(CODE_ALPHABET) for _ in range(7))


def make_key(signing: Ed25519PrivateKey, name: str, code: str, days: int,
             now: float | None = None, key_id: str | None = None) -> tuple[str, dict]:
    code = clean_code(code)
    if len(code) != CODE_LEN or any(c not in CODE_ALPHABET for c in code):
        raise ValueError("The computer code should be 16 letters and numbers, like ABCD-EFGH-JKLM-NPQR.")
    name = clean_name(name)
    if not name:
        raise ValueError("Type the customer's name.")
    now = int(time.time() if now is None else now)
    payload = {"v": 1, "i": key_id or new_key_id(), "n": name, "m": code,
               "e": now + int(days) * 86400 if days else 0, "t": now}
    body = _b64(json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode())
    sig = _b64(signing.sign(f"{PREFIX}.{body}".encode()))
    return f"{PREFIX}.{body}.{sig}", payload


def blocked_ids() -> set[str]:
    return {x.strip().upper() for x in os.environ.get("MIRRORCALL_BLOCKED_KEYS", "").split(",") if x.strip()}


class KeyMaker:
    def __init__(self, signing_b64: str | None = None, password: str | None = None, ip_of=None):
        signing_b64 = os.environ.get("MIRRORCALL_LICENCE_SIGNING_KEY", "") if signing_b64 is None else signing_b64
        self.password = os.environ.get("MIRRORCALL_LICENCE_PASSWORD", "") if password is None else password
        try:
            self.signing = signing_key_from_b64(signing_b64) if signing_b64 else None
        except Exception:
            log.error("MIRRORCALL_LICENCE_SIGNING_KEY is not a valid key; the Key Maker is off")
            self.signing = None
        self.ip_of = ip_of or (lambda r: r.remote or "?")
        self._fails: dict[str, list[float]] = {}

    @property
    def ready(self) -> bool:
        return self.signing is not None and len(self.password) >= MIN_PASSWORD

    def _too_many_fails(self, ip: str) -> bool:
        now = time.time()
        hits = [t for t in self._fails.get(ip, []) if now - t < 3600]
        self._fails[ip] = hits
        return len(hits) >= FAILS_PER_HOUR

    async def make(self, request: web.Request):
        if not self.ready:
            return web.json_response({"error": "The Key Maker isn't set up on this server yet."}, status=503)
        ip = self.ip_of(request)
        if self._too_many_fails(ip):
            return web.json_response({"error": "Too many wrong passwords. Try again in an hour."}, status=429)
        given = request.headers.get("X-Licence-Password", "")
        if not hmac.compare_digest(given.encode(), self.password.encode()):
            self._fails.setdefault(ip, []).append(time.time())
            log.warning("Key Maker: wrong password from %s", ip)
            return web.json_response({"error": "Wrong password."}, status=403)
        try:
            body = await request.json()
        except Exception:
            body = {}
        length = str(body.get("days", ""))
        if length not in LENGTHS:
            return web.json_response({"error": "Pick how long the key lasts."}, status=400)
        try:
            key, p = make_key(self.signing, body.get("name", ""), body.get("code", ""), LENGTHS[length])
        except ValueError as e:
            return web.json_response({"error": str(e)}, status=400)
        log.info("Key made: id=%s name=%s code=%s ends=%s", p["i"], p["n"], p["m"], p["e"] or "never")
        return web.json_response({"key": key, "id": p["i"], "name": p["n"], "ends": p["e"]})

    async def check(self, request: web.Request):
        kid = str(request.query.get("id", ""))[:20].upper()
        return web.json_response({"blocked": bool(kid) and kid in blocked_ids(), "time": int(time.time())})

    async def page(self, request: web.Request):
        from .server import STATIC
        return web.FileResponse(STATIC / "keys.html")


def add_routes(app: web.Application, ip_of=None, maker: KeyMaker | None = None) -> KeyMaker:
    km = maker or KeyMaker(ip_of=ip_of)
    app["keymaker"] = km
    app.router.add_get("/keys", km.page)
    app.router.add_post("/api/keys", km.make)
    app.router.add_get("/api/licence/check", km.check)
    return km
