"""LemonSlice: a live talking avatar from one photo, lip-synced to your microphone voice.

From LemonSlice's documentation (lemonslice.com/docs, WebSocket integration, "Create session" API
reference, and its official example lemonslice-examples/10-websocket-app):
- POST https://lemonslice.com/api/liveai/sessions, header X-API-Key, multipart form with `image`
  (368x560 px, max 4 MB) and `payload` (JSON): transport_type "websocket-livekit" and
  livekit_properties {livekit_url, livekit_token (publish permission)}.
- LemonSlice publishes the avatar's video and audio into YOUR LiveKit room. MirrorCall joins that room
  as a subscribe-only viewer and shows the video.
- Audio in: JSON over the returned websocket_address: {"command": "audio", "audio": base64 PCM16 mono,
  "sampleRate": 16000, "encoding": "PCM16"}, chunks of about 80-100 ms, then {"command": "audio_end"}
  per turn. {"command": "interrupt"}, {"command": "terminate"} ends the session and billing.
  If the socket is gone, POST {"event": "terminate"} to control_url.
- No typed-text input is documented, so MirrorCall does not offer it for LemonSlice.
- Credential check (no generation cost): GET /liveai/sessions?limit=1, and LiveKit's documented
  RoomService ListRooms (POST /twirp/livekit.RoomService/ListRooms with a roomList token).
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import uuid
from typing import Optional
from urllib.parse import urljoin

import aiohttp
import numpy as np

from . import http
from .base import AvatarProvider, Capabilities, KeyField, ProviderError, CONNECTED, GENERATING
from .livekit_token import http_url, make_token

log = logging.getLogger(__name__)

API = "https://lemonslice.com/api/liveai/sessions"
AVATAR_IDENTITY = "lemonslice-avatar-agent"
PHOTO_W, PHOTO_H = 368, 560
MAX_PHOTO = 4 * 1024 * 1024
SAMPLE_RATE = 16000
OUT_RATE = 24000                     # what MirrorCall asks LiveKit for when playing the avatar's voice
MODELS = (("", "LemonSlice default model"), ("flash", "Flash (fastest replies)"), ("pro", "Pro"),
          ("cwm-1", "Character World Model 1"), ("cwm-1-lite", "CWM-1 Lite"))


class LemonSliceProvider(AvatarProvider):
    id = "lemonslice"
    title = "LemonSlice"
    website = "https://lemonslice.com"
    key_page = "https://lemonslice.com/developers"
    price = "plans from $8/month with API access (LemonSlice pricing page)"
    uploads_to = "lemonslice.com"
    capabilities = Capabilities(
        photo_avatar=True, realtime=True, transport="WebRTC through your LiveKit room",
        text_input=False, voice_input=True, avatar_audio=True,
        remote_copy="The photo is sent with each session. LemonSlice may also reframe it and keep that "
                    "copy (its 'edited image'); Zero Data Retention mode, if LemonSlice enabled it for "
                    "your account, keeps nothing.",
        notes=("Needs a LiveKit Cloud project (free plan is enough) to carry the video.",
               "No typed-text input in LemonSlice's API; it follows your voice.",))
    fields = (KeyField("api_key", "LemonSlice API key", hint="lemonslice.com/developers"),
              KeyField("livekit_url", "LiveKit URL", secret=False, hint="wss://your-project.livekit.cloud"),
              KeyField("livekit_key", "LiveKit API key", hint="LiveKit Cloud > Settings > API keys"),
              KeyField("livekit_secret", "LiveKit API secret"))

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._jpeg: Optional[bytes] = None
        self._room = None
        self._ws = None
        self._ws_session: Optional[aiohttp.ClientSession] = None
        self._reader: Optional[asyncio.Task] = None
        self._tasks = []
        self.session_id = ""
        self.control_url = ""
        self.room_name = ""
        self._stopped = False
        self._room_factory = None          # replaceable in tests (default: livekit.rtc.Room)

    # ---------- set-up ----------
    def _lk(self):
        url = (self.creds.get("livekit_url") or "").strip()
        if not url.startswith(("wss://", "ws://")):
            raise ProviderError("The LiveKit URL must start with wss:// (LiveKit Cloud > Settings).")
        return url, self.creds.get("livekit_key", "").strip(), self.creds.get("livekit_secret", "").strip()

    def _headers(self):
        return {"X-API-Key": self.creds.get("api_key", "").strip()}

    async def check_credentials(self) -> str:
        st, body = await http.request("GET", API + "?limit=1", headers=self._headers(), timeout=20)
        if st != 200:
            raise ProviderError(http.explain("LemonSlice", st, body, self.key_page))
        url, key, secret = self._lk()
        tok = make_token(key, secret, "mirrorcall-check", room_list=True, ttl_s=120)
        st2, body2 = await http.request("POST", http_url(url) + "/twirp/livekit.RoomService/ListRooms",
                                        headers={"Authorization": f"Bearer {tok}"}, json_body={}, timeout=20)
        if st2 in (401, 403):
            raise ProviderError("LiveKit did not accept this API key and secret (LiveKit Cloud > Settings > Keys).")
        if st2 != 200:
            raise ProviderError(http.explain("LiveKit", st2, body2))
        return "LemonSlice key accepted. LiveKit project reached."

    async def prepare(self, jpeg: bytes) -> str:
        if len(jpeg) > MAX_PHOTO:
            raise ProviderError("The photo is over LemonSlice's 4 MB limit.")
        self._jpeg = jpeg
        return ("Photo ready (368 x 560, LemonSlice's size). It is sent to LemonSlice when the session "
                "starts, with your consent.")

    # ---------- live session ----------
    async def start(self) -> None:
        if not self._jpeg:
            raise ProviderError("Prepare the avatar first.")
        from livekit import rtc
        url, key, secret = self._lk()
        self.room_name = f"mirrorcall-{uuid.uuid4().hex[:12]}"
        viewer = make_token(key, secret, f"mirrorcall-viewer-{uuid.uuid4().hex[:6]}", self.room_name,
                            name="MirrorCall", can_publish=False, can_subscribe=True, sync_streams=True)
        avatar = make_token(key, secret, AVATAR_IDENTITY, self.room_name, name="LemonSlice Avatar",
                            can_publish=True, can_subscribe=True, sync_streams=True)
        self._room = (self._room_factory or rtc.Room)()
        self._room.on("track_subscribed", self._on_track)
        self._room.on("disconnected", lambda *a: self.on_event("Error", "The LiveKit room closed.")
                      if not self._stopped else None)
        try:
            await self._room.connect(url, viewer)
        except Exception as e:
            raise ProviderError(f"Could not join your LiveKit room: {e}") from e

        opts = self.options
        payload = {"transport_type": "websocket-livekit",
                   "livekit_properties": {"livekit_url": url, "livekit_token": avatar},
                   "audio_sample_rate": SAMPLE_RATE,
                   "aspect_ratio": opts.get("aspect_ratio") or "2x3",
                   "idle_timeout": int(opts.get("idle_timeout") or 60)}
        if opts.get("model"):
            payload["model"] = opts["model"]
        if opts.get("zdr_mode"):
            payload["zdr_mode"] = True
        if opts.get("agent_prompt"):
            payload["agent_prompt"] = str(opts["agent_prompt"])[:500]
        form = aiohttp.FormData()
        form.add_field("image", self._jpeg, filename="photo.jpg", content_type="image/jpeg")
        form.add_field("payload", json.dumps(payload), content_type="application/json")
        st, body = await http.request("POST", API, headers=self._headers(), data=form, timeout=90)
        if st >= 400 or not isinstance(body, dict) or not body.get("websocket_address"):
            await self._leave()
            raise ProviderError(http.explain("LemonSlice", st, body, self.key_page) if st >= 400
                                else "LemonSlice's answer had no session address.")
        self.session_id = body.get("session_id", "")
        cu = body.get("control_url") or (f"{API}/{self.session_id}/control" if self.session_id else "")
        self.control_url = urljoin(API, cu) if cu else ""
        try:
            self._ws_session = aiohttp.ClientSession()
            self._ws = await self._ws_session.ws_connect(body["websocket_address"], max_msg_size=0, heartbeat=20)
        except Exception as e:
            await self.stop()
            raise ProviderError(f"Could not open LemonSlice's audio channel: {e}") from e
        self._reader = asyncio.ensure_future(self._read_ws())

    def _on_track(self, track, publication, participant) -> None:
        from livekit import rtc
        if track.kind == rtc.TrackKind.KIND_VIDEO:
            self._tasks.append(asyncio.ensure_future(self._read_video(track)))
        elif track.kind == rtc.TrackKind.KIND_AUDIO:
            self._tasks.append(asyncio.ensure_future(self._read_audio(track)))

    async def _read_video(self, track) -> None:
        from livekit import rtc
        try:
            async for ev in rtc.VideoStream(track):
                f = ev.frame
                if f.type != rtc.VideoBufferType.RGBA:
                    f = f.convert(rtc.VideoBufferType.RGBA)
                self.on_video(np.frombuffer(f.data, np.uint8).reshape(f.height, f.width, 4)[..., :3].copy())
        except asyncio.CancelledError:
            raise
        except Exception as e:
            if not self._stopped:
                self.on_event("Error", f"LemonSlice video stopped: {e}")

    async def _read_audio(self, track) -> None:
        from livekit import rtc
        try:
            async for ev in rtc.AudioStream(track, sample_rate=OUT_RATE, num_channels=1):
                self.on_audio(np.frombuffer(ev.frame.data, np.int16).copy(), OUT_RATE)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            log.info("LemonSlice audio ended: %s", e)

    async def _read_ws(self) -> None:
        try:
            async for msg in self._ws:
                if msg.type != aiohttp.WSMsgType.TEXT:
                    continue
                try:
                    ev = json.loads(msg.data)
                except ValueError:
                    continue
                if isinstance(ev, dict) and ev.get("command") == "playback_finished":
                    self.on_event(CONNECTED, "Finished speaking.")
        except asyncio.CancelledError:
            raise
        except Exception as e:
            log.info("LemonSlice channel ended: %s", e)
        if not self._stopped:
            self.on_event("Error", "LemonSlice closed the session (it may have reached its idle time).")

    async def _send(self, msg: dict) -> bool:
        ws = self._ws
        if ws is None or ws.closed:
            return False
        try:
            await ws.send_str(json.dumps(msg))
            return True
        except Exception:
            return False

    async def send_audio(self, pcm16: bytes, sample_rate: int) -> None:
        if sample_rate != SAMPLE_RATE:
            raise ProviderError(f"LemonSlice needs {SAMPLE_RATE} Hz audio here.")
        ok = await self._send({"command": "audio", "audio": base64.b64encode(pcm16).decode("ascii"),
                               "sampleRate": sample_rate, "encoding": "PCM16"})
        if not ok:
            raise ProviderError("LemonSlice's audio channel is closed.")
        self.on_event(GENERATING, "")

    async def end_turn(self) -> None:
        await self._send({"command": "audio_end"})

    async def interrupt(self) -> None:
        await self._send({"command": "interrupt"})

    async def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        sent = await self._send({"command": "terminate"})
        if not sent and self.control_url:
            with contextlib.suppress(Exception):
                await http.request("POST", self.control_url, headers=self._headers(),
                                   json_body={"event": "terminate"}, timeout=10)
        if self._reader:
            self._reader.cancel()
        if self._ws is not None:
            with contextlib.suppress(Exception):
                await self._ws.close()
        if self._ws_session is not None:
            with contextlib.suppress(Exception):
                await self._ws_session.close()
        await self._leave()

    async def _leave(self) -> None:
        for t in self._tasks:
            t.cancel()
        self._tasks = []
        if self._room is not None:
            with contextlib.suppress(Exception):
                await self._room.disconnect()
            self._room = None

    async def remove_remote(self, pid: str) -> str:
        return ("LemonSlice gets the photo per session and has no delete call in its public API. "
                "Ask LemonSlice support to delete it, or ask them to turn on Zero Data Retention.")

    async def credits_used(self) -> Optional[float]:
        """Provider-reported credits for this session, from GET /liveai/sessions (if listed)."""
        if not self.session_id:
            return None
        st, body = await http.request("GET", API + "?limit=25", headers=self._headers(), timeout=20)
        if st != 200 or not isinstance(body, dict):
            return None
        for s in body.get("sessions", []):
            if s.get("session_id") == self.session_id and s.get("credits_used") is not None:
                return float(s["credits_used"])
        return None
