"""Full Look through fal.ai: Decart's Lucy realtime model, rented on fal with a fal API key.

The steps follow fal's own Lucy client (the "fal/lucy-webrtc" extension in @fal-ai/client 1.11,
src/realtime/lucy.js) and fal's model pages for decart/lucy-2-5/realtime and decart/lucy-2-6/realtime:

1. A short-lived token is made from your fal key (POST rest.fal.ai/tokens/), then fal's realtime
   WebSocket opens at wss://fal.run/<app>/realtime (msgpack messages). fal_client does both.
2. The first message is the model input: prompt + reference_image_url (a data URI, JPEG, >= 512x512)
   + enable_prompt_expansion.
3. fal answers "ready", which may carry the STUN/TURN servers (iceServers / ice_servers / iceservers).
   If it does not, the servers come in a separate "iceservers" message; if none come within 1 second,
   Google's public STUN server is used, exactly as fal's client does.
4. We open WebRTC with our webcam video and send {"type": "offer", "sdp": ...}.
5. fal sends {"type": "answer", "sdp": ...} (a repeat is ignored) and {"type": "icecandidate",
   "candidate": {...}} messages, which are kept until the answer is in.
6. The redrawn video comes back on the WebRTC track. {"type": "error"} (or fal's own x-fal-error)
   ends the session. Video flows straight between this laptop and Decart; fal only relays the setup.
"""
from __future__ import annotations

import asyncio
import base64
import logging
import threading
import time
from typing import Optional

import numpy as np

from .base import EngineUnavailable

log = logging.getLogger(__name__)

APP = "decart/lucy-2-5"            # fal app; realtime path is "/realtime" (fal's client default)
PROMPT = "Substitute the character in the video with the person in the reference image."
FPS = 30                           # Lucy realtime runs at 1280x720, 30 pictures a second
ICE_GRACE_S = 1.0                  # fal's client waits this long after "ready" for a separate ICE message
FALLBACK_ICE = [{"urls": "stun:stun.l.google.com:19302"}]


def _data_uri(jpeg: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")


def _ice_from(msg: dict):
    return msg.get("iceServers") or msg.get("ice_servers") or msg.get("iceservers")


def _details(e) -> tuple:
    """(HTTP status or None, all the text we know) for errors from fal_client, websockets or fal itself."""
    status = getattr(e, "status_code", None)
    parts = [str(e)]
    resp = getattr(e, "response", None)
    if resp is not None:
        status = status or getattr(resp, "status_code", None) or getattr(resp, "status", None)
        body = getattr(resp, "body", None)
        if isinstance(body, (bytes, bytearray)):
            parts.append(bytes(body[:500]).decode("utf-8", "replace"))
    for attr in ("error", "reason", "error_type"):
        v = getattr(e, attr, None)
        if isinstance(v, str):
            parts.append(v)
    return status, " ".join(parts)


def _friendly(e) -> str:
    status, t = _details(e)
    low = t.lower()
    if (status == 402 or "locked" in low or "credit" in low or "balance" in low or "payment" in low
            or "top up" in low or "billing" in low or "insufficient" in low):
        return "Your fal.ai account has no credits. Add credits at fal.ai/dashboard/billing."
    if status in (401, 403) or "401" in low or "403" in low or "unauthor" in low or "forbidden" in low \
            or ("invalid" in low and "key" in low) or "no user found" in low:
        return "fal.ai did not accept this API key. Check it at fal.ai/dashboard/keys."
    if status == 404 or "404" in low or "not found" in low or "does not exist" in low:
        return ("fal.ai no longer offers this Lucy model. Pick another model for fal.ai on the "
                "Upgrades page.")
    if "timeout" in low or "timed out" in low:
        return "fal.ai did not answer in time. Check your internet and try again."
    return f"Full Look (fal.ai) could not connect: {t[:200]}"


class _CameraTrack:
    """aiortc video track that sends the newest webcam picture, paced at 30 pictures a second."""

    def __new__(cls, *a, **k):
        from aiortc import VideoStreamTrack

        class CameraTrack(VideoStreamTrack):
            def __init__(self):
                super().__init__()
                self.latest: Optional[np.ndarray] = None

            async def recv(self):
                import av
                pts, time_base = await self.next_timestamp()      # aiortc's own 30 fps pacing
                img = self.latest if self.latest is not None else np.zeros((720, 1280, 3), np.uint8)
                frame = av.VideoFrame.from_ndarray(img, format="rgb24")
                frame.pts, frame.time_base = pts, time_base
                return frame
        return CameraTrack()


class FalLucyBackend:
    """Same interface as DecartBackend: start(timeout), send(rgb), close(); callbacks on_frame/on_tick/
    on_state/on_error."""

    def __init__(self, api_key: str, ref_jpeg: bytes, on_frame, on_tick, on_state, on_error, app: str = APP,
                 model: Optional[str] = None):
        self.api_key, self.ref = api_key, ref_jpeg
        self.on_frame, self.on_tick, self.on_state, self.on_error = on_frame, on_tick, on_state, on_error
        self.app = model or app
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._ready = threading.Event()
        self.connect_error: Optional[str] = None
        self.pc = None
        self.track = None
        self.conn = None
        self._cm = None
        self._started_at: Optional[float] = None
        self._ticker = None
        self._stop = False
        self._peer_opening = False
        self._grace = None
        self._has_answer = False
        self._pending_candidates: list = []
        self.ice_urls: list = []           # the STUN/TURN servers this session used (for tests and logs)

    # ----- thread + loop -----
    def start(self, timeout: float) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True, name="full-look-fal")
        self._thread.start()
        if not self._ready.wait(timeout):
            self.connect_error = self.connect_error or "fal.ai did not answer in time."
        if self.connect_error:
            self.close()
            raise EngineUnavailable(self.connect_error)

    def _run(self) -> None:
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        try:
            self.loop.run_until_complete(self._session())
        except Exception as e:
            if not self._ready.is_set():
                self.connect_error = _friendly(e)
                self._ready.set()
            elif not self._stop:
                self.on_error(_friendly(e))
        finally:
            try:
                self.loop.run_until_complete(self._cleanup())
            except Exception:
                pass
            try:
                self.loop.close()
            except Exception:
                pass

    async def _session(self) -> None:
        import fal_client
        client = fal_client.AsyncClient(key=self.api_key)
        self._cm = client.realtime(self.app, path="/realtime")
        self.conn = await self._cm.__aenter__()
        await self.conn.send({"prompt": PROMPT, "reference_image_url": _data_uri(self.ref),
                              "enable_prompt_expansion": True})
        while not self._stop:
            msg = await self.conn.recv()
            if msg is None:
                if not self._ready.is_set():
                    raise RuntimeError("fal.ai closed the connection before the video was set up")
                raise RuntimeError("fal.ai closed the connection")
            await self._handle(msg)

    async def _handle(self, msg: dict) -> None:
        kind = str(msg.get("type") or "").lower()
        if kind == "ready":
            servers = _ice_from(msg)
            if servers:
                await self._open_peer(servers)
            elif not self._peer_opening and self._grace is None:
                self._grace = self.loop.call_later(ICE_GRACE_S, lambda: asyncio.ensure_future(self._grace_open()))
        elif kind in ("iceservers", "ice_servers"):
            if self._peer_opening:
                log.warning("fal.ai sent ICE servers after the video connection was made; ignored")
            else:
                await self._open_peer(_ice_from(msg) or [])
        elif kind == "answer":
            await self._on_answer(msg.get("sdp"))
        elif kind == "icecandidate":
            c = msg.get("candidate")
            if c:
                if self.pc is None or not self._has_answer:
                    self._pending_candidates.append(c)
                else:
                    await self._add_candidate(c)
        elif kind == "error":
            err = msg.get("error") or msg.get("message") or "fal.ai reported an error"
            raise RuntimeError(err if isinstance(err, str) else str(err))
        elif kind == "generation_started":                # Decart's own word, if fal passes it on
            self._start_ticks()
        elif kind in ("prompt_ack", "set_image_ack") and msg.get("success") is False:
            err = msg.get("error") or "the reference photo was not accepted"
            if not self._ready.is_set():
                raise RuntimeError(err)
            self.on_error(f"fal.ai: {err}")

    async def _grace_open(self) -> None:
        self._grace = None
        if self._peer_opening or self._stop:
            return
        try:
            await self._open_peer(None)
        except Exception as e:
            if not self._ready.is_set():
                self.connect_error = _friendly(e)
                self._ready.set()
            else:
                self.on_error(_friendly(e))

    async def _open_peer(self, servers) -> None:
        if self._peer_opening:
            return
        self._peer_opening = True
        if self._grace is not None:
            self._grace.cancel()
            self._grace = None
        from aiortc import RTCConfiguration, RTCIceServer, RTCPeerConnection
        ice = []
        for s in (servers or FALLBACK_ICE):
            urls = s.get("urls") or s.get("url")
            if urls:
                ice.append(RTCIceServer(urls=urls, username=s.get("username"), credential=s.get("credential")))
                self.ice_urls.append(urls)
        self.pc = RTCPeerConnection(RTCConfiguration(iceServers=ice))
        self.track = _CameraTrack()
        self.pc.addTrack(self.track)

        @self.pc.on("track")
        def on_track(track):
            if track.kind == "video":
                asyncio.ensure_future(self._read(track))

        @self.pc.on("connectionstatechange")
        async def on_state():
            st = self.pc.connectionState
            self.on_state(st)
            if st == "failed" and not self._stop:
                self.on_error("Full Look video connection failed (no network path to fal.ai's video server).")

        offer = await self.pc.createOffer()
        await self.pc.setLocalDescription(offer)                 # aiortc puts every candidate in the offer
        await self.conn.send({"type": "offer", "sdp": self.pc.localDescription.sdp})

    async def _on_answer(self, sdp) -> None:
        if self.pc is None or not sdp or self._has_answer:     # a repeated answer is ignored (fal's client)
            return
        from aiortc import RTCSessionDescription
        self._has_answer = True
        await self.pc.setRemoteDescription(RTCSessionDescription(sdp=sdp, type="answer"))
        pending, self._pending_candidates = self._pending_candidates, []
        for c in pending:
            await self._add_candidate(c)
        if not self._ready.is_set():
            self._ready.set()

    async def _add_candidate(self, c: dict) -> None:
        from aiortc.sdp import candidate_from_sdp
        text = (c.get("candidate") or "").strip()
        if not text or self.pc is None:
            return
        if text.startswith("candidate:"):
            text = text[len("candidate:"):]
        try:
            cand = candidate_from_sdp(text)
            cand.sdpMid = c.get("sdpMid")
            cand.sdpMLineIndex = c.get("sdpMLineIndex")
            await self.pc.addIceCandidate(cand)
        except Exception as e:                                   # one odd candidate must not end the call
            log.info("Skipped an ICE candidate from fal.ai: %s", e)

    async def _read(self, track) -> None:
        try:
            while not self._stop:
                frame = await track.recv()
                self._start_ticks()
                self.on_frame(frame.to_ndarray(format="rgb24"))
        except Exception as e:
            if not self._stop:
                self.on_error(f"Full Look video stopped: {e}")

    def _start_ticks(self) -> None:
        """MirrorCall's own seconds count, from the first redrawn picture (fal bills the session itself)."""
        if self._started_at is None:
            self._started_at = time.time()
            self.on_state("generating")
            self._ticker = asyncio.ensure_future(self._tick())

    async def _tick(self) -> None:
        n = 0
        while not self._stop and self._started_at is not None:
            await asyncio.sleep(1)
            n += 1                                    # Windows timers can wake a few ms early: count, then check
            self.on_tick(max(n, int(time.time() - self._started_at)))

    async def _cleanup(self) -> None:
        if self._grace is not None:
            self._grace.cancel()
        if self._ticker is not None:
            self._ticker.cancel()
        if self.pc is not None:
            try:
                await self.pc.close()
            except Exception:
                pass
        if self._cm is not None:
            try:
                await self._cm.__aexit__(None, None, None)
            except Exception:
                pass

    # ----- engine side -----
    def send(self, rgb: np.ndarray) -> None:
        if self.track is not None:
            self.track.latest = rgb

    def close(self) -> None:
        self._stop = True
        loop = self.loop
        if loop is not None and not loop.is_closed() and self.conn is not None:
            try:
                fut = asyncio.run_coroutine_threadsafe(self.conn.close(), loop)
                fut.result(timeout=3)
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=6)
