"""Cloud Face on the app side: access code storage, face cropping and the live connection.

How a frame travels:
  webcam -> MirrorCall finds your face (MediaPipe) -> crops it to 256x256 -> sends it to the GPU
  GPU (LivePortrait) -> the twin's face, photo-real -> back to MirrorCall -> pasted into the photo
The connection runs in its own thread, so a slow network never freezes the app.
"""
from __future__ import annotations

import asyncio
import json
import math
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .paths import data_dir
from .secure_store import SecureStore, secure_delete

CODE_FILE = "cloud_face_code.enc"
SOURCE_SIZE, DRIVER_SIZE = 512, 256
SOURCE_CROP = dict(scale=2.3, vx_ratio=0.0, vy_ratio=-0.125)   # framing the model was trained on
DRIVER_CROP = dict(scale=2.2, vx_ratio=0.0, vy_ratio=-0.1)
MASK_FILE = Path(__file__).parent / "assets" / "cloud_mask.png"   # from LivePortrait (MIT)

# face outline without the forehead + eyebrows: matches the landmark set the model's crops use
_JAW = [234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454]
_BROWS = [276, 282, 283, 285, 293, 295, 296, 300, 334, 336, 46, 52, 53, 55, 63, 65, 66, 70, 105, 107]
_CONTOUR = _JAW + _BROWS


# ---------- access code, encrypted on this computer ----------
def parse(code: str):
    from cloudface.codes import parse_code
    return parse_code(code)


def save_code(code: str, root: Optional[Path] = None) -> None:
    c = parse(code)                     # raises ValueError with a plain message if wrong
    if c.expired:
        raise ValueError("This access code has expired. Ask the seller for a new one.")
    SecureStore().write((root or data_dir()) / CODE_FILE, code.strip().encode())


def load_code(root: Optional[Path] = None):
    p = (root or data_dir()) / CODE_FILE
    if not p.exists():
        return None
    try:
        return parse(SecureStore().read(p).decode())
    except Exception:
        return None


def forget_code(root: Optional[Path] = None) -> None:
    p = (root or data_dir()) / CODE_FILE
    if p.exists():
        secure_delete(p)


# ---------- cropping (same maths as LivePortrait's own cropper, driven by MediaPipe points) ----------
def crop_matrix(lm: np.ndarray, dsize: int, scale: float, vx_ratio: float, vy_ratio: float) -> np.ndarray:
    """2x3 matrix: original image -> square face crop of dsize."""
    pts = lm[_CONTOUR, :2].astype(np.float64)
    eyes = (lm[468, :2] + lm[473, :2]) / 2.0 if len(lm) > 473 else (lm[33, :2] + lm[263, :2]) / 2.0
    mouth = (lm[61, :2] + lm[291, :2]) / 2.0
    uy = mouth - eyes
    n = np.linalg.norm(uy)
    uy = uy / n if n > 1e-3 else np.array([0.0, 1.0])
    ux = np.array([uy[1], -uy[0]])
    angle = math.acos(max(-1.0, min(1.0, ux[0])))
    if ux[1] < 0:
        angle = -angle
    rot = np.array([ux, uy])
    c0 = pts.mean(0)
    r = (pts - c0) @ rot.T
    lt, rb = r.min(0), r.max(0)
    c1 = (lt + rb) / 2
    size = float(max(rb - lt)) * scale
    center = c0 + ux * c1[0] + uy * c1[1] + ux * (vx_ratio * size) + uy * (vy_ratio * size)
    s = dsize / size
    c, si = math.cos(angle), math.sin(angle)
    t = dsize / 2.0
    return np.array([[s * c, s * si, t - s * (c * center[0] + si * center[1])],
                     [-s * si, s * c, t - s * (-si * center[0] + c * center[1])]], np.float32)


def invert(m: np.ndarray) -> np.ndarray:
    return cv2.invertAffineTransform(m.astype(np.float32))


def crop(img: np.ndarray, m: np.ndarray, dsize: int) -> np.ndarray:
    return cv2.warpAffine(img, m, (dsize, dsize), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def jpeg(rgb: np.ndarray, quality: int = 80) -> bytes:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes()


def unjpeg(data: bytes) -> Optional[np.ndarray]:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


class PasteBack:
    """Puts the twin's face crop back into the full photo with a soft edge."""

    def __init__(self, ref: np.ndarray, m_o2c_512: np.ndarray, out_size: int):
        h, w = ref.shape[:2]
        k = out_size / float(SOURCE_SIZE)
        m_out = m_o2c_512.copy()
        m_out *= k                               # original -> crop of out_size
        self.m_c2o = invert(m_out)
        mask = cv2.imread(str(MASK_FILE), cv2.IMREAD_GRAYSCALE)
        if mask is None:                         # fallback: soft ellipse
            mask = np.zeros((512, 512), np.uint8)
            cv2.ellipse(mask, (256, 280), (170, 215), 0, 0, 360, 255, -1)
            mask = cv2.GaussianBlur(mask, (61, 61), 0)
        mask = cv2.resize(mask, (out_size, out_size), interpolation=cv2.INTER_AREA)
        self.mask = cv2.warpAffine(mask, self.m_c2o, (w, h)).astype(np.float32)[..., None] / 255.0
        self.ref = ref.astype(np.float32)
        self.size = (w, h)

    def apply(self, face: np.ndarray) -> np.ndarray:
        big = cv2.warpAffine(face, self.m_c2o, self.size, flags=cv2.INTER_LINEAR).astype(np.float32)
        return np.clip(self.mask * big + (1 - self.mask) * self.ref, 0, 255).astype(np.uint8)


# ---------- the live connection ----------
class CloudClient:
    """Talks to the Cloud Face server in a background thread. Never blocks the caller."""

    MAX_IN_FLIGHT = 2

    def __init__(self, server: str, token: str, out_size: int = 384, quality: int = 80, mode: str = "face",
                 options: Optional[dict] = None):
        self.url = server.rstrip("/").replace("https://", "wss://").replace("http://", "ws://") + "/v1/session"
        self.token = token
        self.mode = mode
        self.options = dict(options or {})
        self.out_size, self.quality = out_size, quality
        self.error: Optional[str] = None
        self.ready = threading.Event()
        self.source_ok = threading.Event()
        self.closed = False
        self.info: dict = {}
        self.left_h: Optional[float] = None
        self._latest = None                 # (frame_id, rgb, received_at)
        self._sent: dict = {}               # frame_id -> send time
        self.rtt_ms = 0.0
        self.received = 0
        self._next_id = 1
        self._loop = asyncio.new_event_loop()
        self._ws = None
        self._lock = threading.Lock()
        self._t = threading.Thread(target=self._run, daemon=True, name="cloud-face")
        self._t.start()

    @property
    def dead(self) -> bool:
        return self.error is not None

    # ----- calls from the app thread -----
    def send_source(self, rgb512: np.ndarray, prefix: bytes = b"") -> None:
        self._submit(b"S" + prefix + jpeg(rgb512, 92))

    def reset(self) -> None:
        self._submit(json.dumps({"type": "reset"}))

    def send_frame(self, rgb256: np.ndarray, prefix: bytes = b"") -> bool:
        if self.dead or not self.source_ok.is_set():
            return False
        now = time.perf_counter()
        with self._lock:
            # forget frames that never came back (dropped by the server as stale)
            self._sent = {k: v for k, v in self._sent.items() if now - v < 1.0}
            if len(self._sent) >= self.MAX_IN_FLIGHT:
                return False
            fid = self._next_id
            self._next_id += 1
            self._sent[fid] = now
        from cloudface.protocol import pack
        self._submit(pack(b"D", fid, prefix + jpeg(rgb256, self.quality if prefix else 75)))
        return True

    def latest(self):
        return self._latest

    def close(self) -> None:
        self.closed = True
        if self._ws is not None:
            asyncio.run_coroutine_threadsafe(self._ws.close(), self._loop)
        self._loop.call_soon_threadsafe(lambda: None)

    def _submit(self, data) -> None:
        if self._ws is None or self.closed:
            return
        coro = self._ws.send_bytes(data) if isinstance(data, bytes) else self._ws.send_str(data)
        asyncio.run_coroutine_threadsafe(coro, self._loop)

    # ----- network thread -----
    def _run(self):
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._main())
        except Exception as e:
            if not self.closed:
                self.error = self.error or f"Cloud connection failed: {e}"
        finally:
            self.ready.set()

    async def _main(self):
        import aiohttp
        from cloudface.protocol import unpack
        timeout = aiohttp.ClientTimeout(total=None, sock_connect=15)
        async with aiohttp.ClientSession(timeout=timeout) as s:
            try:
                ws = await s.ws_connect(self.url, headers={"Authorization": f"Bearer {self.token}"},
                                        heartbeat=10, max_msg_size=4 * 1024 * 1024)
            except Exception as e:
                self.error = f"Can't reach the Cloud Face server ({e.__class__.__name__}). Check your internet."
                return
            self._ws = ws
            await ws.send_str(json.dumps({"type": "hello", "version": 1, "out_size": self.out_size,
                                          "quality": self.quality, "mode": self.mode,
                                          "options": self.options}))
            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    m = json.loads(msg.data)
                    t = m.get("type")
                    if t == "ready":
                        self.info = m
                        self.left_h = m.get("left_h")
                        self.ready.set()
                    elif t == "source_ok":
                        self.source_ok.set()
                    elif t == "usage":
                        self.left_h = m.get("left_h")
                    elif t == "error":
                        self.error = m.get("message", "The cloud server refused the connection.")
                        self.ready.set()
                elif msg.type == aiohttp.WSMsgType.BINARY and msg.data[:1] == b"F":
                    _, fid, data = unpack(msg.data)
                    rgb = unjpeg(data)
                    now = time.perf_counter()
                    with self._lock:
                        sent = self._sent.pop(fid, None)
                    if rgb is not None:
                        if sent is not None:
                            rtt = (now - sent) * 1000
                            self.rtt_ms = rtt if self.received == 0 else 0.8 * self.rtt_ms + 0.2 * rtt
                        self.received += 1
                        if self._latest is None or fid > self._latest[0]:
                            self._latest = (fid, rgb, now)
                elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                    break
            if not self.closed and not self.error:
                self.error = "The Cloud Face server closed the connection."
