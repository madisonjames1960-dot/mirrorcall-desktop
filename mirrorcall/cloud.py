"""Cloud Face Swap on the app side: access code storage and the live connection.

How a frame travels:
  webcam picture + five face points -> the cloud GPU (Face Swap) -> the picture with the chosen face -> back
The connection runs in its own thread, so a slow network never freezes the app.
"""
from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .paths import data_dir
from .secure_store import SecureStore, secure_delete

CODE_FILE = "cloud_face_code.enc"        # file name kept so access codes saved by older versions still work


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


# ---------- pictures ----------
def jpeg(rgb: np.ndarray, quality: int = 80) -> bytes:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes()


def unjpeg(data: bytes) -> Optional[np.ndarray]:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ---------- the live connection ----------
class CloudClient:
    """Talks to the cloud Face Swap server in a background thread. Never blocks the caller."""

    MAX_IN_FLIGHT = 2

    def __init__(self, server: str, token: str, out_size: int = 384, quality: int = 80, mode: str = "swap",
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
        self._t = threading.Thread(target=self._run, daemon=True, name="cloud-swap")
        self._t.start()

    @property
    def dead(self) -> bool:
        return self.error is not None

    # ----- calls from the app thread -----
    def send_source(self, rgb: np.ndarray, prefix: bytes = b"") -> None:
        self._submit(b"S" + prefix + jpeg(rgb, 92))

    def reset(self) -> None:
        self._submit(json.dumps({"type": "reset"}))

    def send_frame(self, rgb: np.ndarray, prefix: bytes = b"") -> bool:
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
        self._submit(pack(b"D", fid, prefix + jpeg(rgb, self.quality if prefix else 75)))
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
                self.error = f"Can't reach the cloud Face Swap server ({e.__class__.__name__}). Check your internet."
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
                self.error = "The cloud Face Swap server closed the connection."
