"""Full Look: the reference photo takes over your whole look - face, hair, head and body - live.

It sends your webcam to a rented live "whole look" model (Decart's Lucy - through fal.ai or Decart
directly) with your photo as the character reference. The servers redraw every picture: the result is
the person in the photo doing your movements. You pay per second from your own account (API key).

Network part: Decart's own (MIT-licensed) connector, kept in mirrorcall/_vendor/decart, over LiveKit
(WebRTC). Everything Decart-specific sits in DecartBackend, so tests can use a stand-in.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import cv2
import numpy as np

from ..paths import data_dir
from .base import EngineParams, EngineUnavailable, TwinEngine

log = logging.getLogger(__name__)

MODEL = "lucy-2.6"                    # Decart's newest realtime model with character reference
PROMPT = "Substitute the character in the video with the person in the reference image."
SEND_W, SEND_H = 1280, 720            # what Decart expects (16:9)
CONNECT_WAIT_S = 40
STALL_S = 6
KEY_FILE = "decart_key.txt"            # older versions
STORE_FILE = "full_look.json"           # {"platform": "fal", "keys": {...}, "models": {"fal": "...", ...}}


# ---------- platforms (plug-ins) ----------
# Each platform that rents a live "photo to video" model is one entry here plus one small backend class:
#   Backend(api_key, ref_jpeg, on_frame, on_tick, on_state, on_error, model=...)
#   .start(timeout) / .send(rgb) / .close()
# on_frame(rgb) gives each redrawn picture back; on_error(text) reports a problem in plain words.
# Adding a new platform later = add a backend + one entry; the rest of MirrorCall stays the same.
# Each platform lists the models it offers; the first one is the default.
@dataclass(frozen=True)
class Platform:
    id: str
    title: str
    key_page: str
    price: str
    backend: Callable[[], type]
    models: Tuple[Tuple[str, str], ...] = ()          # (model id, name people see)

    @property
    def default_model(self) -> str:
        return self.models[0][0] if self.models else ""

    @property
    def short(self) -> str:
        return self.title.split(" (")[0]


# Models a platform has said it will remove: hidden from that date on (a saved choice falls back to the
# platform's default). fal's page for decart/lucy-2-6/realtime: "This model will be removed on
# December 27, 2026." fal's changelog lists Decart, Lucy 2.5 and Lucy 2.6 as stopping on Dec 27, 2026 at
# 00:00 PT (08:00 UTC), and gives no reason. Decart's own platform keeps them (Decart (direct) below).
FAL_LUCY_ENDS = date(2026, 12, 27)
RETIRES = {"decart/lucy-2-6": FAL_LUCY_ENDS, "decart/lucy-2-5": FAL_LUCY_ENDS}


def _offered(models, today: Optional[date] = None):
    today = today or date.today()
    return tuple((m, n) for m, n in models if m not in RETIRES or today < RETIRES[m])


PLATFORMS: Dict[str, Platform] = {
    "fal": Platform("fal", "fal.ai", "https://fal.ai/dashboard/keys",
                    "about $0.02 per second (fal.ai price)", lambda: _fal_backend(),
                    _offered((("decart/lucy-2-5", "Lucy 2.5 (fal stops it on Dec 27, 2026)"),
                              ("decart/lucy-2-6", "Lucy 2.6 (fal stops it on Dec 27, 2026)")))),
    "decart": Platform("decart", "Decart (direct)", "https://platform.decart.ai",
                       "about $0.02 per second (Decart price)", lambda: DecartBackend,
                       (("lucy-2.6", "Lucy 2.6 (newest)"), ("lucy-latest", "Lucy - always the latest"),
                        ("lucy-2.5", "Lucy 2.5"), ("lucy-2.1", "Lucy 2.1 (older)"))),
    # Xmax: no Python kit, so its official Web SDK runs in a hidden Edge/Chrome (engines/xmax.py).
    # Prices from Xmax's Dec 18, 2026 launch: X2.2 about $6/hour (1 credit a second), Flash about $3/hour.
    "xmax": Platform("xmax", "Xmax", "https://platform.xmax.ai",
                     "about $3 an hour (Flash) or $6 an hour (X2.2), Xmax price; new accounts get 600 "
                     "free credits", lambda: _xmax_backend(),
                     (("x2.2", "X2.2 (sharper, up to 1080p)"), ("x2.2-flash", "X2.2 Flash (720p, half the price)"))),
}
DEFAULT_PLATFORM = "fal" if PLATFORMS["fal"].models else "decart"   # fal: no Lucy after Dec 27, 2026
_MODEL_OK = re.compile(r"^[a-z0-9][a-z0-9./-]{1,79}$")


def _xmax_backend():
    from .xmax import XmaxBackend
    return XmaxBackend


def _fal_backend():
    from .fal_lucy import FalLucyBackend
    return FalLucyBackend


# ---------- the user's API keys (kept on this computer only) ----------
def store_path(root: Optional[Path] = None) -> Path:
    return (root or data_dir()) / STORE_FILE


def key_path(root: Optional[Path] = None) -> Path:          # old single-key file (Decart), still read
    return (root or data_dir()) / KEY_FILE


def _read_store(root: Optional[Path] = None) -> dict:
    try:
        d = json.loads(store_path(root).read_text(encoding="utf-8"))
        if isinstance(d, dict):
            d.setdefault("keys", {})
            return d
    except (OSError, ValueError):
        pass
    d = {"platform": DEFAULT_PLATFORM, "keys": {}}
    try:                                                     # move an older Decart key over
        old = key_path(root).read_text(encoding="utf-8").strip()
        if old:
            d["keys"]["decart"] = old
            d["platform"] = "decart"
    except OSError:
        pass
    return d


def _write_store(d: dict, root: Optional[Path] = None) -> None:
    p = store_path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d), encoding="utf-8")
    try:
        os.chmod(p, 0o600)
    except OSError:
        pass


def current_platform(root: Optional[Path] = None) -> str:
    env = os.environ.get("MIRRORCALL_FULLLOOK_PLATFORM", "").strip()
    if env in PLATFORMS:
        return env
    p = _read_store(root).get("platform", DEFAULT_PLATFORM)
    return p if p in PLATFORMS else DEFAULT_PLATFORM


def set_platform(platform: str, root: Optional[Path] = None) -> None:
    if platform not in PLATFORMS:
        raise ValueError(f"Unknown platform: {platform}")
    d = _read_store(root)
    d["platform"] = platform
    _write_store(d, root)


def current_model(root: Optional[Path] = None, platform: Optional[str] = None) -> str:
    """The model chosen for a platform (a saved choice that platform no longer offers falls back)."""
    platform = platform or current_platform(root)
    plat = PLATFORMS[platform]
    env = os.environ.get("MIRRORCALL_FULLLOOK_MODEL", "").strip()
    ids = [m for m, _ in plat.models]
    if env in ids:
        return env
    m = (_read_store(root).get("models", {}) or {}).get(platform, "")
    return m if m in ids else plat.default_model


def set_model(model: str, root: Optional[Path] = None, platform: Optional[str] = None) -> None:
    platform = platform or current_platform(root)
    if model not in [m for m, _ in PLATFORMS[platform].models] or not _MODEL_OK.match(model):
        raise ValueError(f"Unknown model for {platform}: {model}")
    d = _read_store(root)
    d.setdefault("models", {})[platform] = model
    _write_store(d, root)


def load_key(root: Optional[Path] = None, platform: Optional[str] = None) -> Optional[str]:
    platform = platform or current_platform(root)
    env = os.environ.get(f"{platform.upper()}_API_KEY", "").strip()
    if env:
        return env
    k = (_read_store(root).get("keys", {}).get(platform) or "").strip()
    return k or None


def save_key(key: str, root: Optional[Path] = None, platform: Optional[str] = None) -> None:
    key = (key or "").strip()
    if not key or any(c.isspace() for c in key) or len(key) < 10:
        raise ValueError("This does not look like an API key.")
    platform = platform or current_platform(root)
    d = _read_store(root)
    d["keys"][platform] = key
    _write_store(d, root)


def forget_key(root: Optional[Path] = None, platform: Optional[str] = None) -> None:
    platform = platform or current_platform(root)
    d = _read_store(root)
    d["keys"].pop(platform, None)
    _write_store(d, root)
    if platform == "decart":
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
                 base_url: str = "wss://api.decart.ai", model: str = MODEL):
        self.api_key, self.ref = api_key, ref_jpeg
        self.model = model or MODEL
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
        opts = RealtimeConnectOptions(model=models.realtime(self.model), on_remote_stream=on_remote,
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
    title = "Full Look"
    description = "The photo takes over your whole look - face, hair, head and body - live."
    wants_camera = True
    real_scene = True
    needs_test = True
    style_body = False              # the platform already redraws the whole person

    @classmethod
    def availability(cls) -> Optional[str]:
        try:
            import livekit.rtc  # noqa: F401
        except Exception:
            return "Full Look needs the livekit package (run install.bat again)."
        plat = current_platform()
        if not PLATFORMS[plat].models:
            return (f"{PLATFORMS[plat].short} stopped offering Decart's Lucy on Dec 27, 2026. Choose "
                    "Decart (direct) on the Upgrades page.")
        if plat == "xmax":
            from .xmax import find_browser
            if not find_browser():
                return "Full Look (Xmax) needs Microsoft Edge or Google Chrome on this computer."
        if plat == "fal":
            try:
                import aiortc  # noqa: F401
                import fal_client  # noqa: F401
            except Exception:
                return "Full Look (fal.ai) needs the aiortc and fal-client packages (run install.bat again)."
        if not load_key(platform=plat):
            return "Add your API key on the Upgrades page to use Full Look."
        return None

    def __init__(self, key: Optional[str] = None,
                 backend_factory: Optional[Callable[..., object]] = None, platform: Optional[str] = None,
                 model: Optional[str] = None):
        self.platform = platform or current_platform()
        self.model = model or current_model(platform=self.platform)
        self.key = key if key is not None else load_key(platform=self.platform)
        self._factory = backend_factory or PLATFORMS[self.platform].backend()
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
            raise EngineUnavailable(f"Add your {PLATFORMS[self.platform].short} API key on the "
                                    "Upgrades page to use Full Look.")
        ref = reference_jpeg(rgb, landmarks)
        self.backend = self._factory(self.key, ref, self._on_frame, self._on_tick, self._on_state, self._on_error,
                                     model=self.model)
        self._t_start = time.time()
        self.backend.start(CONNECT_WAIT_S)

    def set_neutral(self, driver_landmarks) -> None:
        pass

    def feed_camera(self, rgb, landmarks=None) -> None:
        if self.backend is None:
            return
        now = time.time()
        if now < self._next_send:                  # Lucy runs at 30 pictures a second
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
