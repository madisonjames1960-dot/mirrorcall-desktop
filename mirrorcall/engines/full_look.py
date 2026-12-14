"""Full Look: the reference photo takes over your whole look - face, hair, head and body - live.

It sends your webcam to Decart's realtime model "Lucy" with your photo as the character reference.
Decart's servers redraw every picture: the result is the person in the photo doing your movements.
You pay Decart per second of use, from your own Decart account (API key).

Network part: Decart's own (MIT-licensed) connector, kept in mirrorcall/_vendor/decart, over LiveKit
(WebRTC). Everything Decart-specific sits in DecartBackend, so tests can use a stand-in.
"""
from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from ..paths import data_dir
from .base import EngineParams, EngineUnavailable, TwinEngine

log = logging.getLogger(__name__)

MODEL = "lucy-2.1"                    # Decart's realtime model with character reference
PROMPT = "Substitute the character in the video with the person in the reference image."
SEND_W, SEND_H = 1280, 720            # what Decart expects (16:9)
CONNECT_WAIT_S = 40
STALL_S = 6
KEY_FILE = "decart_key.txt"


# ---------- the user's Decart API key (kept on this computer only) ----------
def key_path(root: Optional[Path] = None) -> Path:
    return (root or data_dir()) / KEY_FILE


def load_key(root: Optional[Path] = None) -> Optional[str]:
    env = os.environ.get("DECART_API_KEY", "").strip()
    if env:
        return env
    p = key_path(root)
    try:
        k = p.read_text(encoding="utf-8").strip()
        return k or None
    except OSError:
        return None


def save_key(key: str, root: Optional[Path] = None) -> None:
    key = (key or "").strip()
    if not key or any(c.isspace() for c in key) or len(key) < 10:
        raise ValueError("This does not look like a Decart API key.")
    p = key_path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(key, encoding="utf-8")
    try:
        os.chmod(p, 0o600)
    except OSError:
        pass


def forget_key(root: Optional[Path] = None) -> None:
    try:
        key_path(root).unlink()
    except OSError:
        pass


def reference_jpeg(rgb: np.ndarray, landmarks=None) -> bytes:
    """Head-and-shoulders crop of the reference photo (what Decart recommends), at least 512 px."""
    img = rgb
    if landmarks is not None and len(landmarks) > 10:
        pts = np.asarray(landmarks)[:, :2]
        x0, y0 = pts.min(0)
        x1, y1 = pts.max(0)
        fw, fh = x1 - x0, y1 - y0
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 + fh * 0.25
        side = max(fw * 2.6, fh * 2.4)
        h, w = rgb.shape[:2]
        a, b = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
        c, d = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
        if c - a > 64 and d - b > 64:
            img = rgb[b:d, a:c]
    s = 768 / max(img.shape[:2])
    if s < 1 or min(img.shape[:2]) < 512:
        s = max(s, 512 / min(img.shape[:2]))
        img = cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))),
                         interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise EngineUnavailable("Could not prepare the reference photo.")
    return buf.tobytes()


def fit_16x9(rgb: np.ndarray, w: int = SEND_W, h: int = SEND_H) -> np.ndarray:
    """Crop to 16:9 (centre) and resize."""
    ih, iw = rgb.shape[:2]
    target = w / h
    if iw / ih > target:
        nw = int(ih * target)
        x = (iw - nw) // 2
        rgb = rgb[:, x:x + nw]
    else:
        nh = int(iw / target)
        y = (ih - nh) // 2
        rgb = rgb[y:y + nh]
    return cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)


# ---------- the Decart connection ----------
class DecartBackend:
    """Talks to Decart in its own asyncio loop (thread). Callbacks: on_frame(rgb), on_tick(seconds),
    on_state(text), on_error(text)."""

    def __init__(self, api_key: str, ref_jpeg: bytes, on_frame, on_tick, on_state, on_error,
                 base_url: str = "wss://api.decart.ai"):
        self.api_key, self.ref = api_key, ref_jpeg
        self.on_frame, self.on_tick, self.on_state, self.on_error = on_frame, on_tick, on_state, on_error
        self.base_url = base_url
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.client = None
        self.source = None
        self._thread: Optional[threading.Thread] = None
        self._ready = threading.Event()
        self.connect_error: Optional[str] = None

    def start(self, timeout: float) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True, name="full-look")
        self._thread.start()
        if not self._ready.wait(timeout):
            self.connect_error = self.connect_error or "Decart did not answer in time."
        if self.connect_error:
            self.close()
            raise EngineUnavailable(self.connect_error)

    def _run(self) -> None:
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        try:
            self.loop.run_until_complete(self._connect())
        except Exception as e:                       # bad key, no credits, no internet...
            self.connect_error = _friendly(e)
            self._ready.set()
            return
        self._ready.set()
        try:
            self.loop.run_forever()
        finally:
            try:
                self.loop.close()
            except Exception:
                pass

    async def _connect(self) -> None:
        from livekit import rtc
        from .._vendor.decart import models
        from .._vendor.decart.realtime import RealtimeClient, RealtimeConnectOptions
        from .._vendor.decart.types import ModelState, Prompt
        self.source = rtc.VideoSource(SEND_W, SEND_H)
        track = rtc.LocalVideoTrack.create_video_track("mirrorcall", self.source)

        def on_remote(remote_track, *_):
            asyncio.ensure_future(self._read(remote_track))
        opts = RealtimeConnectOptions(model=models.realtime(MODEL), on_remote_stream=on_remote,
                                      initial_state=ModelState(prompt=Prompt(text=PROMPT, enhance=True),
                                                               image=self.ref))
        self.client = await RealtimeClient.connect(base_url=self.base_url, api_key=self.api_key,
                                                   local_track=track, options=opts,
                                                   integration="mirrorcall")
        self.client.on("generation_tick", lambda m: self.on_tick(int(getattr(m, "seconds", 0))))
        self.client.on("connection_change", lambda s: self.on_state(str(s)))
        self.client.on("error", lambda e: self.on_error(_friendly(e)))

    async def _read(self, remote_track) -> None:
        from livekit import rtc
        try:
            async for ev in rtc.VideoStream(remote_track):
                f = ev.frame
                if f.type != rtc.VideoBufferType.RGBA:
                    f = f.convert(rtc.VideoBufferType.RGBA)
                arr = np.frombuffer(f.data, np.uint8).reshape(f.height, f.width, 4)[..., :3].copy()
                self.on_frame(arr)
        except Exception as e:
            self.on_error(f"Full Look video stopped: {e}")

    def send(self, rgb: np.ndarray) -> None:
        if self.loop is None or self.source is None or self.loop.is_closed():
            return
        from livekit import rtc
        rgba = cv2.cvtColor(rgb, cv2.COLOR_RGB2RGBA)
        frame = rtc.VideoFrame(rgba.shape[1], rgba.shape[0], rtc.VideoBufferType.RGBA, rgba.tobytes())
        try:
            self.loop.call_soon_threadsafe(self.source.capture_frame, frame)
        except RuntimeError:
            pass

    def close(self) -> None:
        loop = self.loop
        if loop is None or loop.is_closed():
            return
        if self.client is not None:
            try:
                asyncio.run_coroutine_threadsafe(self.client.disconnect(), loop).result(timeout=5)
            except Exception:
                pass
        try:
            loop.call_soon_threadsafe(loop.stop)
        except RuntimeError:
            pass
        if self._thread is not None:
            self._thread.join(timeout=5)


def _friendly(e) -> str:
    t = str(e)
    low = t.lower()
    if "401" in low or "403" in low or "api key" in low or "unauthor" in low or "invalid" in low and "key" in low:
        return "Decart did not accept this API key. Check it at platform.decart.ai."
    if "402" in low or "credit" in low or "payment" in low or "balance" in low:
        return "Your Decart account has no credits left. Add credits at platform.decart.ai."
    if "timeout" in low or "timed out" in low:
        return "Decart did not answer in time. Check your internet and try again."
    return f"Full Look could not connect: {t[:200]}"


# ---------- the engine ----------
def _card(text: str, w: int = 1280, h: int = 720) -> np.ndarray:
    img = np.full((h, w, 3), 22, np.uint8)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 2)
    cv2.putText(img, text, ((w - tw) // 2, (h + th) // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (230, 230, 230), 2,
                cv2.LINE_AA)
    return img


class FullLookEngine(TwinEngine):
    name = "full_look"
    title = "Full Look (Decart)"
    description = "The photo takes over your whole look - face, hair, head and body - live."
    rank = 30
    wants_camera = True
    real_scene = True
    needs_test = True
    style_body = False              # Decart already redraws the whole person

    @classmethod
    def availability(cls) -> Optional[str]:
        try:
            import livekit.rtc  # noqa: F401
        except Exception:
            return "Full Look needs the livekit package (run install.bat again)."
        if not load_key():
            return "Add your Decart API key on the Upgrades page to use Full Look."
        return None

    def __init__(self, quality: str = "medium", key: Optional[str] = None,
                 backend_factory: Optional[Callable[..., object]] = None):
        self.key = key if key is not None else load_key()
        self._factory = backend_factory or DecartBackend
        self.backend = None
        self._last: Optional[np.ndarray] = None
        self._waiting = _card("Connecting to Full Look...")
        self._t_last = 0.0
        self._t_start = 0.0
        self._frames = 0
        self._sent = 0
        self._billed = 0
        self._err: Optional[str] = None
        self._fps_t, self._fps_n, self._fps = time.time(), 0, 0.0
        self._next_send = 0.0

    # --- callbacks from the network thread ---
    def _on_frame(self, rgb):
        self._last = rgb
        self._t_last = time.time()
        self._frames += 1
        self._fps_n += 1
        dt = self._t_last - self._fps_t
        if dt >= 1.0:
            self._fps = self._fps_n / dt
            self._fps_t, self._fps_n = self._t_last, 0

    def _on_tick(self, seconds: int):
        self._billed = max(self._billed, seconds)

    def _on_state(self, s: str):
        if s == "disconnected":
            self._err = self._err or "Full Look disconnected."

    def _on_error(self, msg: str):
        self._err = msg

    # --- engine interface ---
    def load_reference(self, rgb, landmarks) -> None:
        if not self.key:
            raise EngineUnavailable("Add your Decart API key on the Upgrades page to use Full Look.")
        ref = reference_jpeg(rgb, landmarks)
        self.backend = self._factory(self.key, ref, self._on_frame, self._on_tick, self._on_state, self._on_error)
        self._t_start = time.time()
        self.backend.start(CONNECT_WAIT_S)

    def set_neutral(self, driver_landmarks) -> None:
        pass

    def feed_camera(self, rgb, landmarks=None) -> None:
        if self.backend is None:
            return
        now = time.time()
        if now < self._next_send:                  # Decart runs at 30 pictures a second
            return
        self._next_send = now + 1 / 30
        self.backend.send(fit_16x9(rgb))
        self._sent += 1

    def render(self, driver_landmarks, params: EngineParams) -> np.ndarray:
        now = time.time()
        if self._err:
            raise EngineUnavailable(self._err)
        if self._last is None:
            if self._t_start and now - self._t_start > CONNECT_WAIT_S + 10:
                raise EngineUnavailable("Full Look sends no pictures back.")
            return self._waiting
        if now - self._t_last > STALL_S:
            raise EngineUnavailable("Full Look stopped sending pictures.")
        return self._last

    @property
    def ready(self) -> bool:
        return True

    @property
    def calibrated(self) -> bool:
        return True

    @property
    def stats(self) -> dict:
        return {"frames": self._frames, "fps": round(self._fps, 1), "sent": self._sent,
                "billed_s": self._billed}

    def close(self) -> None:
        b, self.backend = self.backend, None
        if b is not None:
            try:
                b.close()
            except Exception:
                pass
