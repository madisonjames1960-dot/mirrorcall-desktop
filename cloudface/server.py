"""MirrorCall Cloud Face server - runs on a rented NVIDIA GPU (e.g. RunPod).

  python -m cloudface.server            (env: CLOUDFACE_SECRET, PORT=8000, MAX_SESSIONS=2)

- Only customers with a valid, signed access code can connect.
- Hours are counted per customer; when their hours are used up, new sessions are refused.
- Frames are processed newest-first: if the network is slow, old frames are skipped (low delay).
- Optional: stops the GPU server by itself after it has been idle (saves money), see IDLE_STOP_MIN.
"""
from __future__ import annotations

import asyncio
import functools
import json
import logging
import os
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
from aiohttp import WSMsgType, web

from . import protocol as P
from .codes import verify_token
from .renderers import MODES, make_renderer_for

log = logging.getLogger("cloudface")
USAGE_FILE = Path(os.environ.get("CLOUDFACE_USAGE", "/workspace/cloudface_usage.json"))
MAX_MSG = 2 * 1024 * 1024
MAX_SWAP_SIDE = 1280          # face swap keeps the webcam picture's size, up to this


def decode_jpeg(data: bytes, size) -> np.ndarray:
    """size = square side (face mode) or None = keep the picture's own shape (face swap)."""
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("bad image")
    if size is None:
        h, w = img.shape[:2]
        k = MAX_SWAP_SIDE / max(h, w)
        if k < 1:
            img = cv2.resize(img, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
    elif img.shape[:2] != (size, size):
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def decode_swap(data: bytes):
    """Face Swap message body: five face points + JPEG. Returns (rgb, points), points scaled to the image."""
    kps, jpg = P.unpack_kps(data)
    img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("bad image")
    h, w = img.shape[:2]
    k = MAX_SWAP_SIDE / max(h, w)
    if k < 1:
        img = cv2.resize(img, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
        kps = kps * k
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB), kps


def encode_jpeg(rgb: np.ndarray, size, quality: int) -> bytes:
    if size is not None and rgb.shape[0] != size:
        rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes()


class Usage:
    """Hours used per customer, saved to disk (survives restarts)."""

    def __init__(self, path: Path):
        self.path = path
        try:
            self.data = json.loads(path.read_text())
        except Exception:
            self.data = {}

    def used_h(self, customer: str) -> float:
        return self.data.get(customer, 0.0) / 3600.0

    def add(self, customer: str, seconds: float) -> None:
        self.data[customer] = self.data.get(customer, 0.0) + max(0.0, seconds)

    def save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data))
            tmp.replace(self.path)
        except Exception as e:
            log.warning("usage not saved: %s", e)


class CloudFace:
    def __init__(self, secret: str, renderer=None, max_sessions: int = 2, idle_stop_min: float = 0,
                 usage_path: Path = USAGE_FILE, swap_renderer=None, modes=None):
        if len(secret) < 16:
            raise ValueError("CLOUDFACE_SECRET must be at least 16 characters")
        self.secret = secret
        self._renderers = {}
        if renderer is not None:
            self._renderers["face"] = renderer
        if swap_renderer is not None:
            self._renderers["swap"] = swap_renderer
        if modes is None:
            modes = tuple(self._renderers) or tuple(
                m.strip() for m in os.environ.get("CLOUDFACE_MODES", "face").split(",") if m.strip() in MODES)
        self.modes = tuple(modes)
        self._make_lock = asyncio.Lock()
        self.max_sessions = max_sessions
        self.sessions = 0
        self.usage = Usage(usage_path)
        self.idle_stop_min = idle_stop_min
        self.last_active = time.time()
        self._gpu_lock = asyncio.Lock()

    def _auth(self, request: web.Request):
        h = request.headers.get("Authorization", "")
        token = h[7:] if h.startswith("Bearer ") else ""
        return verify_token(self.secret, token)

    # ---------- HTTP ----------
    async def renderer_for(self, mode: str):
        """The renderer for a mode, created once (loading AI models takes a while)."""
        if mode not in self.modes:
            return None
        async with self._make_lock:
            if mode not in self._renderers:
                self._renderers[mode] = await asyncio.get_running_loop().run_in_executor(
                    None, make_renderer_for, mode)
        return self._renderers[mode]

    async def health(self, request):
        loaded = {m: getattr(r, "name", "?") for m, r in self._renderers.items()}
        gpu = next((getattr(r, "gpu", "?") for r in self._renderers.values()), "?")
        return web.json_response({"ok": True, "modes": list(self.modes), "loaded": loaded,
                                  "renderer": loaded.get("face", next(iter(loaded.values()), "loading")),
                                  "gpu": gpu, "sessions": self.sessions, "max_sessions": self.max_sessions})

    async def check(self, request):
        data = self._auth(request)
        if not data:
            return web.json_response({"ok": False, "message": "This access code is not valid or has expired."},
                                     status=403)
        left = data["h"] - self.usage.used_h(data["c"])
        return web.json_response({"ok": left > 0, "customer": data["c"], "left_h": round(left, 2),
                                  "message": "OK" if left > 0 else "All hours on this code are used up."})

    # ---------- live session ----------
    async def session(self, request):
        data = self._auth(request)
        ws = web.WebSocketResponse(max_msg_size=MAX_MSG, heartbeat=15)
        await ws.prepare(request)

        async def refuse(code, message):
            await ws.send_json({"type": "error", "code": code, "message": message})
            await ws.close()
            return ws

        if not data:
            return await refuse("auth", "This access code is not valid or has expired.")
        customer = data["c"]
        if self.usage.used_h(customer) >= data["h"]:
            return await refuse("limit", "All hours on this access code are used up.")
        if self.sessions >= self.max_sessions:
            return await refuse("busy", "The cloud server is full right now. Try again in a minute.")
        self.sessions += 1
        self.last_active = time.time()
        renderer = None                      # chosen by the app's "hello" (face or swap mode)
        mode = "face"
        sizes = {"src": P.SOURCE_SIZE, "drv": P.DRIVER_SIZE}
        out_size, quality = 384, 80
        latest = {"frame": None}
        wake = asyncio.Event()
        reset = {"flag": True}
        started = time.time()
        counted = started
        source_ready = False

        async def worker():
            nonlocal counted
            while not ws.closed:
                await wake.wait()
                wake.clear()
                item, latest["frame"] = latest["frame"], None
                if item is None:
                    continue
                fid, jpg = item
                try:
                    async with self._gpu_lock:
                        r, reset["flag"] = reset["flag"], False
                        loop = asyncio.get_running_loop()
                        if mode == "swap":
                            drv, kps = decode_swap(jpg)
                            out = await loop.run_in_executor(None, functools.partial(renderer.render, drv, r, kps, **opts))
                        else:
                            drv = decode_jpeg(jpg, sizes["drv"])
                            out = await loop.run_in_executor(None, renderer.render, drv, r)
                    await ws.send_bytes(P.pack(b"F", fid, encode_jpeg(out, out_size if mode == "face" else None, quality)))
                except Exception as e:
                    log.warning("frame failed: %s", e)
                now = time.time()
                if now - counted >= 30:
                    self.usage.add(customer, now - counted)
                    counted = now
                    self.usage.save()
                    left = data["h"] - self.usage.used_h(customer)
                    await ws.send_json({"type": "usage", "used_h": round(self.usage.used_h(customer), 3),
                                        "left_h": round(left, 3)})
                    if left <= 0:
                        await ws.send_json({"type": "error", "code": "limit",
                                            "message": "All hours on this access code are used up."})
                        await ws.close()

        task = asyncio.create_task(worker())
        try:
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    try:
                        m = json.loads(msg.data)
                    except ValueError:
                        continue
                    if m.get("type") == "hello":
                        out_size = int(np.clip(int(m.get("out_size", 384)), 128, 512))
                        quality = int(np.clip(int(m.get("quality", 80)), 50, 95))
                        mode = str(m.get("mode", "face"))
                        o = m.get("options") if isinstance(m.get("options"), dict) else {}
                        opts = {"high": bool(o.get("high", True)), "keep_mouth": bool(o.get("keep_mouth", False))}
                        try:
                            renderer = await self.renderer_for(mode)
                        except Exception as e:
                            log.warning("renderer %s failed to load: %s", mode, e)
                            renderer = None
                        if renderer is None:
                            await ws.send_json({"type": "error", "code": "mode",
                                                "message": f"This cloud server does not offer {mode} mode."})
                            await ws.close()
                            break
                        if mode == "swap":
                            sizes = {"src": None, "drv": None}
                        await ws.send_json({"type": "ready", "gpu": renderer.gpu, "renderer": renderer.name, "mode": mode,
                                            "left_h": round(data["h"] - self.usage.used_h(customer), 2)})
                    elif m.get("type") == "reset":
                        reset["flag"] = True
                elif msg.type == WSMsgType.BINARY:
                    kind = msg.data[:1]
                    if kind == b"S" and renderer is not None:
                        try:
                            async with self._gpu_lock:
                                loop = asyncio.get_running_loop()
                                if mode == "swap":
                                    src, kps = decode_swap(msg.data[1:])
                                    await loop.run_in_executor(None, renderer.prepare, src, kps)
                                else:
                                    src = decode_jpeg(msg.data[1:], sizes["src"])
                                    await loop.run_in_executor(None, renderer.prepare, src)
                            reset["flag"] = True
                            source_ready = True
                            await ws.send_json({"type": "source_ok"})
                        except Exception as e:
                            await ws.send_json({"type": "error", "code": "source", "message": f"Photo not usable: {e}"})
                    elif kind == b"D" and source_ready:
                        _, fid, jpg = P.unpack(msg.data)
                        latest["frame"] = (fid, jpg)          # newest wins: stale frames are dropped
                        wake.set()
                        self.last_active = time.time()
        finally:
            task.cancel()
            self.usage.add(customer, time.time() - counted)
            self.usage.save()
            self.sessions -= 1
            self.last_active = time.time()
        return ws

    # ---------- save money: stop the GPU when nobody uses it ----------
    async def idle_watch(self):
        if self.idle_stop_min <= 0:
            return
        while True:
            await asyncio.sleep(60)
            if self.sessions == 0 and time.time() - self.last_active > self.idle_stop_min * 60:
                pod = os.environ.get("RUNPOD_POD_ID")
                log.warning("Idle for %s min - stopping this GPU server to save money", self.idle_stop_min)
                if pod and shutil.which("runpodctl"):
                    subprocess.run(["runpodctl", "stop", "pod", pod], timeout=60)
                return


def build_app(cf: CloudFace) -> web.Application:
    app = web.Application(client_max_size=MAX_MSG)
    app["cf"] = cf
    app.router.add_get("/health", cf.health)
    app.router.add_get("/v1/check", cf.check)
    app.router.add_get("/v1/session", cf.session)

    async def bg(app):
        t = asyncio.create_task(cf.idle_watch())
        yield
        t.cancel()
    app.cleanup_ctx.append(bg)
    return app


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    secret = os.environ.get("CLOUDFACE_SECRET", "")
    modes = [m.strip() for m in os.environ.get("CLOUDFACE_MODES", "face").split(",") if m.strip() in MODES]
    loaded = {}
    for m in modes:                     # load the AI models now, so the first call doesn't wait
        loaded[m] = make_renderer_for(m)
        log.info("Mode %s ready: %s on %s", m, loaded[m].name, loaded[m].gpu)
    cf = CloudFace(secret, loaded.get("face"), max_sessions=int(os.environ.get("MAX_SESSIONS", "2")),
                   idle_stop_min=float(os.environ.get("IDLE_STOP_MIN", "0")),
                   swap_renderer=loaded.get("swap"), modes=modes)
    web.run_app(build_app(cf), host="0.0.0.0", port=int(os.environ.get("PORT", "8000")), print=None)


if __name__ == "__main__":
    main()
