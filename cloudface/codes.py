"""Customer access codes for MirrorCall Cloud Face.

The seller (you) makes a code for each paying customer:  python -m cloudface.make_code ...
A code holds: which server, which customer, how many hours, and until when - signed with
your secret, so it can't be faked or changed. Customers paste it once in MirrorCall.

Format:  MCF1.<server url, base64>.<payload, base64>.<signature>
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from dataclasses import dataclass
from typing import Optional

PREFIX = "MCF1"


def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).decode().rstrip("=")


def _unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


@dataclass
class AccessCode:
    server: str
    customer: str
    hours: float
    expires: int
    token: str          # the part sent to the server (payload.signature)

    @property
    def expired(self) -> bool:
        return time.time() > self.expires


def make_code(secret: str, server: str, customer: str, hours: float, days: int) -> str:
    if len(secret) < 16:
        raise ValueError("secret must be at least 16 characters")
    server = server.strip().rstrip("/")
    if not server.startswith("https://") and not server.startswith("http://localhost") \
            and not server.startswith("http://127.0.0.1"):
        raise ValueError("server must start with https://")
    payload = _b64(json.dumps({"c": customer.strip()[:40], "h": float(hours),
                               "e": int(time.time() + days * 86400)}, separators=(",", ":")).encode())
    sig = _b64(hmac.new(secret.encode(), f"{PREFIX}.{payload}".encode(), hashlib.sha256).digest()[:20])
    return f"{PREFIX}.{_b64(server.encode())}.{payload}.{sig}"


def parse_code(code: str) -> AccessCode:
    """Read a code on the customer's computer (no secret needed; the server checks the signature)."""
    parts = (code or "").strip().split(".")
    if len(parts) != 4 or parts[0] != PREFIX:
        raise ValueError("This is not a MirrorCall cloud access code. Copy the whole code.")
    try:
        server = _unb64(parts[1]).decode()
        data = json.loads(_unb64(parts[2]))
        return AccessCode(server=server, customer=str(data["c"]), hours=float(data["h"]),
                          expires=int(data["e"]), token=f"{parts[2]}.{parts[3]}")
    except Exception:
        raise ValueError("This code is damaged. Copy the whole code again.") from None


def verify_token(secret: str, token: str) -> Optional[dict]:
    """Server side: returns {'c','h','e'} if the token is genuine and not expired, else None."""
    try:
        payload, sig = token.split(".")
        good = _b64(hmac.new(secret.encode(), f"{PREFIX}.{payload}".encode(), hashlib.sha256).digest()[:20])
        if not hmac.compare_digest(good, sig):
            return None
        data = json.loads(_unb64(payload))
        if time.time() > int(data["e"]):
            return None
        return data
    except Exception:
        return None
