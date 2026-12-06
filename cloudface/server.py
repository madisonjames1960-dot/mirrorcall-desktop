"""MirrorCall Cloud Face server - runs on a rented NVIDIA GPU (e.g. RunPod).

  python -m cloudface.server            (env: CLOUDFACE_SECRET, PORT=8000, MAX_SESSIONS=2)

- Only customers with a valid, signed access code can connect.
- Hours are counted per customer; when their hours are used up, new sessions are refused.
- Frames are processed newest-first: if the network is slow, old frames are skipped (low delay).
- Optional: stops the GPU server by itself after it has been idle (saves money), see IDLE_STOP_MIN.
"""
from __future__ import annotations

import asyncio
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
from .renderers import make_renderer

log = logging.getLogger("cloudface")
USAGE_FILE = Path(os.environ.get("CLOUDFACE_USAGE", "/workspace/cloudface_usage.json"))
MAX_MSG = 2 * 1024 * 1024


def decode_jpeg(data: bytes, size: int) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("bad image")
    if img.shape[:2] != (size, size):
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def encode_jpeg(rgb: np.ndarray, size: int, quality: int) -> bytes:
    if rgb.shape[0] != size:
        rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes()


LATENCY_PAGE = """<!doctype html><html><head><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MirrorCall delay test</title><style>body{font:18px system-ui;margin:2em;max-width:36em}b{font-size:1.6em}</style>
</head><body><h2>MirrorCall Cloud delay test</h2><p id="s">Measuring... (about 10 seconds)</p><div id="r"></div>
<script>
(async()=>{const t=[];for(let i=0;i<40;i++){const a=performance.now();
try{await fetch('health?x='+Math.random(),{cache:'no-store'});t.push(performance.now()-a);}catch(e){}
await new Promise(r=>setTimeout(r,200));}
if(!t.length){document.getElementById('s').textContent='Could not reach the server.';return;}
t.sort((a,b)=>a-b);const q=p=>Math.round(t[Math.min(t.length-1,Math.floor(p*t.length))]);
const med=q(0.5),p90=q(0.9);document.getElementById('s').textContent='Done ('+t.length+' tries).';
document.getElementById('r').innerHTML='Typical delay: <b>'+med+' ms</b><br>Slow moments (90%): <b>'+p90+' ms</b><br><br>'+
(med<120?'Good for live calls.':med<200?'OK for calls (small lip delay, MirrorCall corrects it).':'Too slow for smooth calls from here.')+
'<br><br>Please send a screenshot of this page.';})();
</script></body></html>"""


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
                 usage_path: Path = USAGE_FILE):
        if len(secret) < 16:
            raise ValueError("CLOUDFACE_SECRET must be at least 16 characters")
        self.secret = secret
        self.renderer_factory = (lambda: renderer) if renderer is not None else make_renderer
        self._shared = renderer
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
    async def health(self, request):
        r = self._shared
        return web.json_response({"ok": True, "renderer": getattr(r, "name", "loading"),
                                  "gpu": getattr(r, "gpu", "?"), "sessions": self.sessions,
                                  "max_sessions": self.max_sessions})

    async def latency(self, request):
        """A page anyone can open in a browser (laptop or phone) to measure the delay to this server."""
        return web.Response(text=LATENCY_PAGE, content_type="text/html")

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
        renderer = self._shared or self.renderer_factory()
        self._shared = self._shared or renderer
        mine = renderer.session() if hasattr(renderer, "session") else renderer   # this customer's own state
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
                    drv = decode_jpeg(jpg, P.DRIVER_SIZE)
                    async with self._gpu_lock:
                        r, reset["flag"] = reset["flag"], False
                        out = await asyncio.get_running_loop().run_in_executor(None, mine.render, drv, r)
                    await ws.send_bytes(P.pack(b"F", fid, encode_jpeg(out, out_size, quality)))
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
                        if "smooth" in m and hasattr(renderer, "session"):
                            mine = renderer.session(smooth=bool(m["smooth"]))
                        await ws.send_json({"type": "ready", "gpu": renderer.gpu, "renderer": renderer.name,
                                            "left_h": round(data["h"] - self.usage.used_h(customer), 2)})
                    elif m.get("type") == "reset":
                        reset["flag"] = True
                elif msg.type == WSMsgType.BINARY:
                    kind = msg.data[:1]
                    if kind == b"S":
                        try:
                            src = decode_jpeg(msg.data[1:], P.SOURCE_SIZE)
                            async with self._gpu_lock:
                                await asyncio.get_running_loop().run_in_executor(None, mine.prepare, src)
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
    app.router.add_get("/latency", cf.latency)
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
    renderer = make_renderer()          # load the AI models now, so the first customer doesn't wait
    cf = CloudFace(secret, renderer, max_sessions=int(os.environ.get("MAX_SESSIONS", "2")),
                   idle_stop_min=float(os.environ.get("IDLE_STOP_MIN", "0")))
    log.info("Cloud Face ready on %s (%s)", renderer.gpu, renderer.name)
    # HOST=127.0.0.1 for MirrorCall Pro (private, this computer only); 0.0.0.0 on a cloud server
    web.run_app(build_app(cf), host=os.environ.get("HOST", "0.0.0.0"), port=int(os.environ.get("PORT", "8000")),
                print=None)


if __name__ == "__main__":
    main()
