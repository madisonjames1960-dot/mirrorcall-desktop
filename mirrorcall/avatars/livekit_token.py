"""LiveKit access tokens, made on this computer from your own LiveKit project key and secret.

Format from LiveKit's documentation (docs.livekit.io, "Tokens & grants"): a JWT signed with the API
secret (HS256, the same as LiveKit's own livekit-api package), with iss = API key, sub = identity,
nbf / exp, and a "video" grant. Omitted canPublish / canSubscribe / canPublishData are GRANTED by
LiveKit, so this always writes them out.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from typing import Optional


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def make_token(api_key: str, api_secret: str, identity: str, room: Optional[str] = None, *,
               name: str = "", can_publish: bool = False, can_subscribe: bool = True,
               can_publish_data: Optional[bool] = None, room_list: bool = False,
               ttl_s: int = 3600, sync_streams: bool = False, now: Optional[float] = None) -> str:
    if not api_key or not api_secret:
        raise ValueError("LiveKit API key and secret are needed.")
    t = int(now if now is not None else time.time())
    video = {}
    if room is not None:
        video.update({"roomJoin": True, "room": room, "canPublish": bool(can_publish),
                      "canSubscribe": bool(can_subscribe),
                      "canPublishData": bool(can_publish if can_publish_data is None else can_publish_data)})
    if room_list:
        video["roomList"] = True
    claims = {"iss": api_key, "sub": identity, "nbf": t - 10, "exp": t + int(ttl_s), "video": video}
    if name:
        claims["name"] = name
    if sync_streams:
        claims["roomConfig"] = {"syncStreams": True}
    header = {"alg": "HS256", "typ": "JWT"}
    signing = _b64(json.dumps(header, separators=(",", ":")).encode()) + "." + \
        _b64(json.dumps(claims, separators=(",", ":")).encode())
    sig = hmac.new(api_secret.encode(), signing.encode(), hashlib.sha256).digest()
    return signing + "." + _b64(sig)


def http_url(ws_url: str) -> str:
    """wss://x.livekit.cloud -> https://x.livekit.cloud (server API address)."""
    u = (ws_url or "").strip().rstrip("/")
    if u.startswith("wss://"):
        return "https://" + u[6:]
    if u.startswith("ws://"):
        return "http://" + u[5:]
    return u
