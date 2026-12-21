"""Signaling server: rooms, host/guest WebSocket relay, static pages.

Security:
- Only someone with the HOST KEY can create a call room.
- Room ids are random; host tokens are signed with the host key (HMAC) and expire.
- A room holds at most one host and one guest.
- Messages are size-limited and only known message types are relayed.
- Rooms expire automatically.

Reliability:
- Host tokens are signed, so if the server restarts (deploy, sleep) the host page can
  "resume" its room and both sides reconnect by themselves.
- App-level ping/pong lets browsers notice a dead connection quickly and reconnect.
- Optional Cloudflare TURN relay (free tier) so calls work on strict mobile networks.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import logging
import os
import secrets
import time
from dataclasses import dataclass, field
from pathlib import Path

import aiohttp
from aiohttp import WSMsgType, web

log = logging.getLogger("mirrorcall.calls")

STATIC = Path(__file__).parent / "static"
MAX_MSG_BYTES = 64 * 1024
ROOM_TTL_S = 3 * 60 * 60          # a room lives at most 3 hours
IDLE_ROOM_TTL_S = 30 * 60         # an empty room is removed after 30 minutes
CREATE_LIMIT_PER_HOUR = 30        # room creations per IP per hour
RELAY_TYPES = {"offer", "answer", "ice", "bye", "state", "hello"}
TURN_TTL_S = 4 * 60 * 60          # relay credentials outlive the longest room
CF_TURN_API = os.environ.get("CF_TURN_API_BASE", "https://rtc.live.cloudflare.com/v1/turn/keys")
STUN_ONLY = [{"urls": ["stun:stun.cloudflare.com:3478", "stun:stun.l.google.com:19302"]}]

DEFAULT_TAG = "Digital twin"


def clean_tag(text) -> str:
    """Wording shown in the guest's join notice. Never blank."""
    t = " ".join("".join(ch for ch in str(text or "") if ch.isprintable()).split())[:32].strip()
    return t if len(t) >= 3 else DEFAULT_TAG


def clean_name(text) -> str:
    return " ".join(str(text or "").split())[:40] or "MirrorCall host"


# ---------- signed host tokens ----------
def make_host_token(key: str, room_id: str, exp: int) -> str:
    sig = hmac.new(key.encode(), f"{room_id}|{exp}".encode(), hashlib.sha256).digest()
    return f"{exp}.{base64.urlsafe_b64encode(sig[:24]).decode().rstrip('=')}"


def check_host_token(key: str, room_id: str, token: str, now: float | None = None) -> bool:
    try:
        exp_s, _ = token.split(".", 1)
        exp = int(exp_s)
    except (ValueError, AttributeError):
        return False
    if exp < (now or time.time()):
        return False
    return hmac.compare_digest(make_host_token(key, room_id, exp).encode(), token.encode())


def token_expiry(token: str) -> int:
    return int(token.split(".", 1)[0])


@dataclass
class Room:
    id: str
    host_token: str
    host_name: str
    tag: str = DEFAULT_TAG
    expires: float = field(default_factory=lambda: time.time() + ROOM_TTL_S)
    last_active: float = field(default_factory=time.time)
    host: web.WebSocketResponse | None = None
    guest: web.WebSocketResponse | None = None
    ice: list | None = None

    def peer_of(self, role: str):
        return self.guest if role == "host" else self.host

    def expired(self, now: float) -> bool:
        if now > self.expires:
            return True
        empty = self.host is None and self.guest is None
        return empty and now - self.last_active > IDLE_ROOM_TTL_S


class TurnProvider:
    """Short-lived relay credentials from Cloudflare Realtime TURN (free tier).

    Needs env CF_TURN_KEY_ID and CF_TURN_API_TOKEN. Without them (or if Cloudflare
    can't be reached) calls fall back to STUN only - which works on most Wi-Fi.
    """

    def __init__(self, key_id: str | None = None, api_token: str | None = None):
        self.key_id = key_id if key_id is not None else os.environ.get("CF_TURN_KEY_ID", "")
        self.api_token = api_token if api_token is not None else os.environ.get("CF_TURN_API_TOKEN", "")
        self.session: aiohttp.ClientSession | None = None

    @property
    def enabled(self) -> bool:
        return bool(self.key_id and self.api_token)

    async def ice_servers(self, room_id: str) -> list:
        if not self.enabled or self.session is None:
            return STUN_ONLY
        url = f"{CF_TURN_API}/{self.key_id}/credentials/generate-ice-servers"
        try:
            async with self.session.post(
                    url, json={"ttl": TURN_TTL_S, "customIdentifier": room_id},
                    headers={"Authorization": f"Bearer {self.api_token}"},
                    timeout=aiohttp.ClientTimeout(total=6)) as r:
                if r.status not in (200, 201):
                    log.warning("TURN credentials failed: HTTP %s", r.status)
                    return STUN_ONLY
                data = await r.json()
        except Exception as e:  # network error, bad JSON
            log.warning("TURN credentials failed: %s", e)
            return STUN_ONLY
        return filter_ice(data.get("iceServers"))


def filter_ice(servers) -> list:
    """Keep well-formed entries; drop port-53 URLs that browsers often block."""
    out = []
    items = servers if isinstance(servers, list) else [servers] if isinstance(servers, dict) else []
    for s in items:
        if not isinstance(s, dict):
            continue
        urls = s.get("urls")
        urls = [urls] if isinstance(urls, str) else urls if isinstance(urls, list) else []
        urls = [u for u in urls if isinstance(u, str) and not u.split("?", 1)[0].endswith(":53")]
        if not urls:
            continue
        entry = {"urls": urls}
        if s.get("username"):
            entry["username"] = str(s["username"])
            entry["credential"] = str(s.get("credential", ""))
        out.append(entry)
    return out or STUN_ONLY


class CallServer:
    def __init__(self, host_key: str, ice_servers: list[dict] | None = None,
                 turn: TurnProvider | None = None):
        if len(host_key) < 16:
            raise ValueError("host key must be at least 16 characters")
        self.host_key = host_key
        self.static_ice = ice_servers          # fixed list from env (optional, old style)
        self.turn = turn or TurnProvider()
        self.rooms: dict[str, Room] = {}
        self._creates: dict[str, list[float]] = {}

    # ---------- helpers ----------
    def _ip(self, request: web.Request) -> str:
        ip = request.remote or "?"
        if os.environ.get("TRUST_PROXY") == "1":  # behind Render's proxy: use the real visitor IP
            ip = request.headers.get("X-Forwarded-For", ip).split(",")[0].strip()
        return ip

    def _rate_ok(self, ip: str) -> bool:
        now = time.time()
        hits = [t for t in self._creates.get(ip, []) if now - t < 3600]
        if len(hits) >= CREATE_LIMIT_PER_HOUR:
            self._creates[ip] = hits
            return False
        hits.append(now)
        self._creates[ip] = hits
        return True

    def cleanup(self) -> int:
        now = time.time()
        dead = [rid for rid, r in self.rooms.items() if r.expired(now)]
        for rid in dead:
            room = self.rooms.pop(rid)
            for ws in (room.host, room.guest):
                if ws is not None and not ws.closed:
                    asyncio.ensure_future(ws.close(code=4000, message=b"room expired"))
        return len(dead)

    async def _ice_for(self, room: Room) -> list:
        if room.ice is None:
            room.ice = self.static_ice or await self.turn.ice_servers(room.id)
        return room.ice

    # ---------- HTTP ----------
    async def page(self, request: web.Request) -> web.FileResponse:
        return web.FileResponse(STATIC / "host.html")

    async def join_page(self, request: web.Request):
        # Always serve the guest page: it shows "call not available" itself, and can wait
        # for the host to come back if the server restarted during a call.
        status = 200 if request.match_info["room"] in self.rooms else 404
        return web.FileResponse(STATIC / "guest.html", status=status)

    async def health(self, request: web.Request):
        return web.json_response({"ok": True, "rooms": len(self.rooms), "relay": self.turn.enabled})

    async def create_room(self, request: web.Request):
        key = request.headers.get("X-Host-Key", "")
        if not hmac.compare_digest(key.encode(), self.host_key.encode()):
            return web.json_response({"error": "Wrong host key"}, status=403)
        if not self._rate_ok(self._ip(request)):
            return web.json_response({"error": "Too many calls created. Wait a bit."}, status=429)
        try:
            body = await request.json()
        except Exception:
            body = {}
        self.cleanup()
        rid = new_room_id(self.rooms)
        exp = int(time.time() + ROOM_TTL_S)
        room = Room(id=rid, host_token=make_host_token(self.host_key, rid, exp),
                    host_name=clean_name(body.get("name")), tag=clean_tag(body.get("tag")), expires=exp)
        self.rooms[rid] = room
        log.info("room created %s", rid)
        return web.json_response({"room": rid, "hostToken": room.host_token, "joinPath": f"/{rid}"})

    async def resume_room(self, request: web.Request):
        """Host page reloads, or server restarted: bring the room back with the signed token."""
        rid = request.match_info["room"]
        try:
            body = await request.json()
        except Exception:
            body = {}
        token = str(body.get("hostToken", ""))
        if not check_host_token(self.host_key, rid, token):
            return web.json_response({"error": "This call has ended."}, status=410)
        room = self.rooms.get(rid)
        if room is None:
            room = Room(id=rid, host_token=token, host_name=clean_name(body.get("name")),
                        tag=clean_tag(body.get("tag")), expires=token_expiry(token))
            self.rooms[rid] = room
            log.info("room resumed %s", rid)
        room.last_active = time.time()
        return web.json_response({"ok": True, "joinPath": f"/{rid}"})

    async def room_info(self, request: web.Request):
        room = self.rooms.get(request.match_info["room"])
        if room is None:
            return web.json_response({"error": "This call has ended or the link is wrong."}, status=404)
        return web.json_response({"hostName": room.host_name, "tag": room.tag,
                                  "iceServers": await self._ice_for(room),
                                  "busy": room.guest is not None and not room.guest.closed})

    # ---------- WebSocket ----------
    async def websocket(self, request: web.Request):
        q = request.query
        room = self.rooms.get(q.get("room", ""))
        role = q.get("role", "")
        if room is None or role not in ("host", "guest"):
            raise web.HTTPNotFound()
        if role == "host" and not hmac.compare_digest(q.get("token", "").encode(),
                                                       room.host_token.encode()):
            raise web.HTTPForbidden()

        ws = web.WebSocketResponse(max_msg_size=MAX_MSG_BYTES, heartbeat=20)
        await ws.prepare(request)

        current = getattr(room, role)
        if current is not None and not current.closed:
            # A newer connection from the same side wins (page reload, network change).
            setattr(room, role, ws)  # take the slot first so the old socket can't announce "left"
            await current.close(code=4001, message=b"replaced")
        setattr(room, role, ws)
        room.last_active = time.time()

        peer = room.peer_of(role)
        peer_here = peer is not None and not peer.closed
        await ws.send_json({"type": "welcome", "role": role, "peerPresent": peer_here})
        if peer_here:
            await peer.send_json({"type": "peer-joined", "role": role})

        try:
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    continue
                try:
                    data = json.loads(msg.data)
                except ValueError:
                    continue
                if not isinstance(data, dict):
                    continue
                if data.get("type") == "ping":
                    await ws.send_json({"type": "pong"})
                    continue
                if data.get("type") not in RELAY_TYPES:
                    continue
                room.last_active = time.time()
                peer = room.peer_of(role)
                if peer is not None and not peer.closed:
                    await peer.send_str(msg.data)
        finally:
            still_mine = getattr(room, role) is ws
            if still_mine:
                setattr(room, role, None)
            room.last_active = time.time()
            peer = room.peer_of(role)
            if still_mine and peer is not None and not peer.closed:
                try:
                    await peer.send_json({"type": "peer-left", "role": role})
                except Exception:
                    pass
        return ws


ROOM_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz23456789"  # no 0/O, 1/l/I
ROOM_ID_LEN = 10  # ~58 bits: can't be guessed, and rooms expire + are rate-limited


def new_room_id(existing) -> str:
    while True:
        rid = "".join(secrets.choice(ROOM_ALPHABET) for _ in range(ROOM_ID_LEN))
        if rid not in existing:
            return rid


@web.middleware
async def security_headers(request: web.Request, handler):
    resp = await handler(request)
    resp.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
        "media-src 'self' blob: mediastream:; connect-src 'self' ws: wss:; "
        "frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["Referrer-Policy"] = "no-referrer"
    resp.headers["Permissions-Policy"] = "camera=(self), microphone=(self)"
    resp.headers["Cache-Control"] = "no-store"
    return resp


def build_app(host_key: str, ice_servers: list[dict] | None = None,
              turn: TurnProvider | None = None, keymaker=None) -> web.Application:
    srv = CallServer(host_key, ice_servers, turn)
    app = web.Application(middlewares=[security_headers], client_max_size=16 * 1024)
    app["server"] = srv
    app.router.add_get("/", lambda r: web.HTTPFound("/host"))
    app.router.add_get("/host", srv.page)
    app.router.add_get("/join/{room}", srv.join_page)
    app.router.add_get("/health", srv.health)
    app.router.add_post("/api/rooms", srv.create_room)
    app.router.add_get("/api/rooms/{room}", srv.room_info)
    app.router.add_post("/api/rooms/{room}/resume", srv.resume_room)
    app.router.add_get("/ws", srv.websocket)
    from . import licence_keys                                    # Key Maker + licence check
    licence_keys.add_routes(app, ip_of=srv._ip, maker=keymaker)
    app.router.add_static("/static/", STATIC, show_index=False)
    app.router.add_get(r"/{room:[A-Za-z0-9_-]{8,20}}", srv.join_page)  # short invite link

    async def background(app):
        srv.turn.session = aiohttp.ClientSession()

        async def loop():
            while True:
                await asyncio.sleep(60)
                srv.cleanup()
        task = asyncio.create_task(loop())
        yield
        task.cancel()
        await srv.turn.session.close()
    app.cleanup_ctx.append(background)
    return app


def ice_from_env() -> list[dict] | None:
    """Optional fixed TURN relay (any provider) via env vars. Cloudflare TURN is preferred."""
    url = os.environ.get("MIRRORCALL_TURN_URL")
    if not url:
        return None
    return [{"urls": ["stun:stun.l.google.com:19302"]},
            {"urls": [u.strip() for u in url.split(",")],
             "username": os.environ.get("MIRRORCALL_TURN_USER", ""),
             "credential": os.environ.get("MIRRORCALL_TURN_PASS", "")}]
