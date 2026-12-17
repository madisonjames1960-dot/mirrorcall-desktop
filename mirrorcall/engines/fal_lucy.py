"""Full Look through fal.ai: Decart's Lucy realtime model, rented on fal with a fal API key.

How fal connects (from fal's model page for decart/lucy*/realtime):
1. A short-lived token is made from your fal key, then a fal realtime WebSocket opens (msgpack messages).
2. We send the prompt + the reference photo (a data URI).
3. fal sends "iceservers"; we open a WebRTC connection with our webcam video and send an "offer".
4. fal sends the "answer" (and "icecandidate"s); video flows straight between this laptop and Decart.
5. "generation_started" = the redrawn video is coming back.
"""
from __future__ import annotations

import asyncio
import base64
import fractions
import logging
import threading
import time
from typing import Optional

import numpy as np

from .base import EngineUnavailable

log = logging.getLogger(__name__)

APP = "decart/lucy-2-6"            # fal app; realtime path is "/realtime"
PROMPT = "Substitute the character in the video with the person in the reference image."
FPS = 25


def _data_uri(jpeg: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")


def _friendly(e) -> str:
    t = str(e)
    low = t.lower()
    if "401" in low or "403" in low or "unauthor" in low or ("invalid" in low and "key" in low):
        return "fal.ai did not accept this API key. Check it at fal.ai/dashboard/keys."
    if "locked" in low or "credit" in low or "balance" in low or "402" in low or "payment" in low:
        return "Your fal.ai account has no credits. Add credits at fal.ai/dashboard/billing."
    if "timeout" in low or "timed out" in low:
        return "fal.ai did not answer in time. Check your internet and try again."
    return f"Full Look (fal.ai) could not connect: {t[:200]}"


class _CameraTrack:
    """aiortc video track that sends the newest webcam picture."""

    def __new__(cls, *a, **k):
        from aiortc import VideoStreamTrack

        class CameraTrack(VideoStreamTrack):
            def __init__(self):
                super().__init__()
                self.latest: Optional[np.ndarray] = None
                self._t0 = None

            async def recv(self):
                import av
                await asyncio.sleep(1 / FPS)
                if self._t0 is None:
                    self._t0 = time.time()
                img = self.latest if self.latest is not None else np.zeros((720, 1280, 3), np.uint8)
                frame = av.VideoFrame.from_ndarray(img, format="rgb24")
                frame.pts = int((time.time() - self._t0) * 90000)
                frame.time_base = fractions.Fraction(1, 90000)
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
        self._stop = False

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
        ticker = None
        while not self._stop:
            msg = await self.conn.recv()
            if msg is None:
                raise RuntimeError("fal.ai closed the connection")
            kind = str(msg.get("type", "")).lower()
            if kind in ("iceservers", "ice_servers"):
                servers = msg.get("iceservers") or msg.get("iceServers") or msg.get("ice_servers") or []
                await self._open_peer(servers)
            elif kind == "answer":
                from aiortc import RTCSessionDescription
                await self.pc.setRemoteDescription(RTCSessionDescription(sdp=msg["sdp"], type="answer"))
                if not self._ready.is_set():
                    self._ready.set()
            elif kind == "icecandidate":
                await self._add_candidate(msg.get("candidate") or {})
            elif kind == "generation_started":
                self._started_at = time.time()
                self.on_state("generating")
                if ticker is None:
                    ticker = asyncio.ensure_future(self._tick())
            elif kind in ("prompt_ack", "set_image_ack"):
                if msg.get("success") is False:
                    err = msg.get("error") or "the reference photo was not accepted"
                    if not self._ready.is_set():
                        raise RuntimeError(err)
                    self.on_error(f"fal.ai: {err}")
            elif kind == "error":
                err = msg.get("error") or msg.get("message") or str(msg)
                raise RuntimeError(err)
            elif kind == "ice-restart":
                raise RuntimeError("connection needs a restart")      # MirrorCall reconnects by itself

    async def _open_peer(self, servers) -> None:
        from aiortc import RTCConfiguration, RTCIceServer, RTCPeerConnection
        ice = []
        for s in servers:
            urls = s.get("urls") or s.get("url")
            if urls:
                ice.append(RTCIceServer(urls=urls, username=s.get("username"), credential=s.get("credential")))
        self.pc = RTCPeerConnection(RTCConfiguration(iceServers=ice) if ice else None)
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
            if st in ("failed", "closed") and not self._stop:
                self.on_error(f"Full Look video connection {st}.")

        offer = await self.pc.createOffer()
        await self.pc.setLocalDescription(offer)                 # aiortc gathers all candidates here
        await self.conn.send({"type": "offer", "sdp": self.pc.localDescription.sdp})

    async def _add_candidate(self, c: dict) -> None:
        from aiortc.sdp import candidate_from_sdp
        text = c.get("candidate") or ""
        if not text or self.pc is None:
            return
        if text.startswith("candidate:"):
            text = text[len("candidate:"):]
        cand = candidate_from_sdp(text)
        cand.sdpMid = c.get("sdpMid")
        cand.sdpMLineIndex = c.get("sdpMLineIndex")
        await self.pc.addIceCandidate(cand)

    async def _read(self, track) -> None:
        try:
            while not self._stop:
                frame = await track.recv()
                self.on_frame(frame.to_ndarray(format="rgb24"))
        except Exception as e:
            if not self._stop:
                self.on_error(f"Full Look video stopped: {e}")

    async def _tick(self) -> None:
        while not self._stop and self._started_at is not None:
            await asyncio.sleep(1)
            self.on_tick(int(time.time() - self._started_at))

    async def _cleanup(self) -> None:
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
                fut = asyncio.run_coroutine_threadsafe(self.conn._ws.close(), loop)
                fut.result(timeout=3)
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=6)
