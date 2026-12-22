"""Full Look on Xmax (X2.2 / X2.2-Flash): your webcam redrawn live as the person in your photo.

Xmax offers only browser and phone kits, no Python kit. So MirrorCall runs Xmax's official Web SDK
(@xmaxai/web-sdk 2.2.1, MIT, kept in mirrorcall/assets/xmax/sdk) inside a hidden Microsoft Edge (every
Windows 10/11 PC has it) or Google Chrome, and talks to that page over a private link on this computer:

    MirrorCall --(webcam pictures, JPEG)--> 127.0.0.1 page --(Xmax SDK, Agora RTC)--> Xmax
    MirrorCall <--(redrawn pictures, JPEG)-- 127.0.0.1 page <------------------------- Xmax

The link listens on 127.0.0.1 only and needs a one-time secret; only the page MirrorCall started can join.
If MirrorCall stops (or crashes), the page sees the link close and ends the Xmax session, so nothing
keeps running and costing money. The browser uses a throw-away profile, deleted afterwards.

Backend interface (same as the other Full Look platforms, see full_look.py):
    XmaxBackend(api_key, ref_jpeg, on_frame, on_tick, on_state, on_error, model=...)
    .start(timeout) / .send(rgb) / .close()
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from .base import EngineUnavailable

log = logging.getLogger(__name__)

ASSETS = Path(__file__).resolve().parent.parent / "assets" / "xmax"
SDK_DIR = ASSETS / "sdk"
SDK_VERSION = "2.2.1"
# Xmax's own example prompt for "Character Swapping" (README of @xmaxai/web-sdk 2.2.1):
# "replace the character in the video with the character in the reference image".
PROMPT = "视频中角色替换成参考图中角色"
ENVIRONMENT = "global"                 # Xmax's international service (api.xmax.ai); the SDK default is China
SEND_W, SEND_H, FPS = 1280, 720, 30    # what MirrorCall sends; the SDK scales to the model's size
JPEG_IN = 85                           # quality of the webcam pictures sent to the page
DEFAULT_MODEL = "x2.2"


# ---------- finding a browser ----------
def _windows_candidates() -> List[Path]:
    out = []
    for env in ("PROGRAMFILES(X86)", "PROGRAMFILES", "LOCALAPPDATA"):
        base = os.environ.get(env)
        if not base:
            continue
        out.append(Path(base) / "Microsoft" / "Edge" / "Application" / "msedge.exe")
        out.append(Path(base) / "Google" / "Chrome" / "Application" / "chrome.exe")
    return out


def find_browser() -> Optional[str]:
    """Microsoft Edge first (built into Windows 10/11), then Google Chrome. MIRRORCALL_BROWSER overrides."""
    env = os.environ.get("MIRRORCALL_BROWSER", "").strip()
    if env:
        return env if Path(env).exists() or shutil.which(env) else None
    if sys.platform == "win32":
        for p in _windows_candidates():
            if p.exists():
                return str(p)
    for name in ("msedge", "microsoft-edge", "google-chrome", "google-chrome-stable", "chromium",
                 "chromium-browser", "chrome"):
        p = shutil.which(name)
        if p:
            return p
    if sys.platform == "darwin":
        for p in ("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
                  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"):
            if Path(p).exists():
                return p
    return None


def browser_flags(user_dir: str, url: str) -> List[str]:
    return ["--headless=new", f"--user-data-dir={user_dir}", "--no-first-run", "--no-default-browser-check",
            "--disable-extensions", "--disable-sync", "--disable-default-apps", "--mute-audio",
            "--disable-background-networking", "--disable-component-update", "--no-pings",
            "--autoplay-policy=no-user-gesture-required", "--disable-background-timer-throttling",
            "--disable-renderer-backgrounding", "--disable-backgrounding-occluded-windows",
            "--window-size=1280,720", url]


def sdk_ok(sdk_dir: Path = SDK_DIR) -> str:
    """Checks the bundled Xmax SDK files against their recorded SHA-256 (proves nothing was changed)."""
    import hashlib
    sums = (sdk_dir / "SHA256SUMS").read_text(encoding="utf-8").split("\n")
    n = 0
    for line in sums:
        if not line.strip():
            continue
        h, name = line.split(None, 1)
        got = hashlib.sha256((sdk_dir / name.strip().lstrip("./")).read_bytes()).hexdigest()
        if got != h:
            raise RuntimeError(f"Xmax SDK file changed: {name.strip()}")
        n += 1
    if n == 0:
        raise RuntimeError("Xmax SDK file list is empty")
    return f"Xmax Web SDK {SDK_VERSION}: {n} files verified"


# ---------- plain-words problems ----------
def friendly(code: str = "", message: str = "", api_code="") -> str:
    low = f"{code} {message} {api_code}".lower()
    if code == "NO_CREDITS" or any(w in low for w in ("insufficient", "credit", "balance", "402", "quota")):
        return "Your Xmax account has no credits left. Add credits at platform.xmax.ai."
    if code == "INVALID_API_KEY" or any(w in low for w in ("401", "403", "unauthor", "api key", "apikey",
                                                             "invalid key", "forbidden")):
        return "Xmax did not accept this API key. Check it at platform.xmax.ai."
    if code == "UNSAFE_IMAGE":
        return "Xmax's safety check refused this photo. Try a different photo of the same person."
    if code == "TIMEOUT" or "timeout" in low or "timed out" in low:
        return "Xmax did not answer in time. Check your internet and try again."
    if code == "NETWORK_ERROR":
        return "Could not reach Xmax. Check your internet and try again."
    if code == "UPLOAD_ERROR":
        return "Could not send your photo to Xmax. Check your internet and try again."
    return f"Full Look (Xmax) could not connect: {(message or code)[:200]}"


# ---------- the link ----------
class XmaxBackend:
    """Starts the private link + hidden browser page, and passes pictures both ways.
    Callbacks: on_frame(rgb), on_tick(seconds), on_state(text), on_error(text)."""

    def __init__(self, api_key: str, ref_jpeg: bytes, on_frame, on_tick, on_state, on_error,
                 model: str = DEFAULT_MODEL, sdk_dir: Optional[Path] = None, browser: Optional[str] = None,
                 launch: bool = True, no_input_stop_s: float = 15.0):
        self.api_key, self.ref = api_key, ref_jpeg
        self.model = model or DEFAULT_MODEL
        self.on_frame, self.on_tick, self.on_state, self.on_error = on_frame, on_tick, on_state, on_error
        self.sdk_dir = Path(sdk_dir) if sdk_dir else SDK_DIR
        self.browser = browser
        self.launch = launch                    # tests can join as the page themselves
        self.no_input_stop_s = no_input_stop_s  # the page ends the session if no pictures come for this long
        self.token = secrets.token_urlsafe(24)
        self.port = 0
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._runner = None
        self._ws = None
        self._proc: Optional[subprocess.Popen] = None
        self._profile: Optional[str] = None
        self._listening = threading.Event()
        self._started = threading.Event()
        self._closed = threading.Event()
        self._stopped = threading.Event()
        self.connect_error: Optional[str] = None
        self.hello: dict = {}
        self.balance: Optional[float] = None
        self.generating = False
        self._in_flight = 0
        self._lock = threading.Lock()
        self.sent = 0
        self.received = 0

    # --- start ---
    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/bridge.html#{self.token}"

    def start(self, timeout: float) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True, name="full-look-xmax")
        self._thread.start()
        if not self._listening.wait(10):
            self._fail_start("Full Look (Xmax) could not open its private link on this computer.")
        if self.launch:
            try:
                self._launch_browser()
            except EngineUnavailable as e:
                self._fail_start(str(e))
        t_end = time.time() + timeout
        while time.time() < t_end and not self._started.is_set() and not self.connect_error:
            if self._proc is not None and self._proc.poll() is not None and self._ws is None:
                self.connect_error = "The hidden browser for Full Look (Xmax) closed straight away."
                break
            time.sleep(0.05)
        if not self._started.is_set() and not self.connect_error:
            self.connect_error = "Xmax did not answer in time. Check your internet and try again."
        if self.connect_error:
            self._fail_start(self.connect_error)

    def _fail_start(self, msg: str):
        self.connect_error = msg
        self.close()
        raise EngineUnavailable(msg)

    def _launch_browser(self) -> None:
        exe = self.browser or find_browser()
        if not exe:
            raise EngineUnavailable("Full Look (Xmax) needs Microsoft Edge or Google Chrome on this computer.")
        self._profile = tempfile.mkdtemp(prefix="mirrorcall-xmax-")
        kw = {}
        if sys.platform == "win32":
            kw["creationflags"] = 0x08000000          # CREATE_NO_WINDOW
        try:
            self._proc = subprocess.Popen([exe] + browser_flags(self._profile, self.url),
                                          stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                          stderr=subprocess.DEVNULL, **kw)
        except OSError as e:
            raise EngineUnavailable(f"Could not start the hidden browser for Full Look (Xmax): {e}")

    def _run(self) -> None:
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        try:
            self.loop.run_until_complete(self._serve())
        except Exception as e:
            self.connect_error = f"Full Look (Xmax) could not open its private link: {e}"
            self._listening.set()
            return
        self._listening.set()
        try:
            self.loop.run_forever()
        finally:
            try:
                self.loop.run_until_complete(self._runner.cleanup())
            except Exception:
                pass
            try:
                self.loop.close()
            except Exception:
                pass

    async def _serve(self) -> None:
        from aiohttp import web
        app = web.Application(client_max_size=8 * 1024 * 1024)
        app.router.add_get("/ws", self._ws_handler)
        app.router.add_get("/bridge.html", lambda r: self._file(ASSETS / "bridge.html"))
        app.router.add_get("/bridge.js", lambda r: self._file(ASSETS / "bridge.js"))
        app.router.add_get("/sdk/{name:.+}", self._sdk_file)
        self._runner = web.AppRunner(app, access_log=None)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        self.port = site._server.sockets[0].getsockname()[1]

    @staticmethod
    def _file(path: Path):
        from aiohttp import web
        if not path.is_file():
            raise web.HTTPNotFound()
        ctype = {".js": "text/javascript", ".html": "text/html", ".txt": "text/plain"}.get(path.suffix,
                                                                                        "application/octet-stream")
        return web.Response(body=path.read_bytes(), content_type=ctype,
                            headers={"Cache-Control": "no-store"})

    async def _sdk_file(self, request):
        from aiohttp import web
        root = self.sdk_dir.resolve()
        p = (root / request.match_info["name"]).resolve()
        if root not in p.parents or not p.is_file():        # never serve anything outside the SDK folder
            raise web.HTTPNotFound()
        return self._file(p)

    async def _ws_handler(self, request):
        from aiohttp import WSMsgType, web
        if not secrets.compare_digest(request.query.get("t", ""), self.token) or self._ws is not None:
            raise web.HTTPForbidden()
        ws = web.WebSocketResponse(max_msg_size=8 * 1024 * 1024, heartbeat=10)
        await ws.prepare(request)
        self._ws = ws
        await ws.send_str(json.dumps({
            "type": "start", "apiKey": self.api_key, "model": self.model, "prompt": PROMPT,
            "environment": ENVIRONMENT, "width": SEND_W, "height": SEND_H, "fps": FPS,
            "reference": base64.b64encode(self.ref).decode("ascii"),
            "noInputStopMs": int(self.no_input_stop_s * 1000),
        }))
        async for msg in ws:
            if msg.type == WSMsgType.BINARY:
                self._got_picture(msg.data)
            elif msg.type == WSMsgType.TEXT:
                try:
                    self._got_message(json.loads(msg.data))
                except (ValueError, TypeError):
                    pass
            elif msg.type in (WSMsgType.ERROR, WSMsgType.CLOSE):
                break
        if not self._closed.is_set() and not self.connect_error:
            self.on_error("Full Look (Xmax) link closed.")
        self._stopped.set()
        return ws

    def _got_message(self, m: dict) -> None:
        t = m.get("type")
        if t == "hello":
            self.hello = m
        elif t == "started":
            self._started.set()
        elif t == "generating":
            self.generating = True
            self.on_state("generating")
        elif t == "state":
            s = str(m.get("state", ""))
            self.on_state(s.lower())
        elif t == "tick":
            self.on_tick(int(m.get("seconds", 0)))
        elif t == "balance":
            try:
                self.balance = float(m.get("credits"))
            except (TypeError, ValueError):
                pass
        elif t == "error":
            text = friendly(str(m.get("code", "")), str(m.get("message", "")), m.get("apiCode", ""))
            if not self._started.is_set():
                self.connect_error = text
            else:
                self.on_error(text)
        elif t == "stopped":
            self._stopped.set()
        elif t == "log":
            log.info("xmax page: %s", m.get("text"))

    def _got_picture(self, data: bytes) -> None:
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return
        self.received += 1
        self.on_frame(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    # --- pictures in ---
    def send(self, rgb: np.ndarray) -> None:
        loop, ws = self.loop, self._ws
        if loop is None or ws is None or loop.is_closed() or self._closed.is_set():
            return
        with self._lock:
            if self._in_flight > 2:
                return                                # never queue up: a late picture is worse than none
            self._in_flight += 1
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, JPEG_IN])
        if not ok:
            with self._lock:
                self._in_flight -= 1
            return

        async def go(b=buf.tobytes()):
            try:
                if not ws.closed:
                    await ws.send_bytes(b)
                    self.sent += 1
            except Exception:
                pass
            finally:
                with self._lock:
                    self._in_flight -= 1
        try:
            asyncio.run_coroutine_threadsafe(go(), loop)
        except RuntimeError:
            with self._lock:
                self._in_flight -= 1

    # --- stop ---
    def close(self) -> None:
        if self._closed.is_set():
            return
        self._closed.set()
        loop = self.loop
        if loop is not None and not loop.is_closed():
            async def bye():
                ws = self._ws
                if ws is not None and not ws.closed:
                    try:
                        await ws.send_str(json.dumps({"type": "stop"}))
                    except Exception:
                        pass
            try:
                asyncio.run_coroutine_threadsafe(bye(), loop).result(timeout=3)
            except Exception:
                pass
            if self._ws is not None:
                self._stopped.wait(5)               # the page ends the Xmax session (stops billing)

            async def shut():
                ws = self._ws
                if ws is not None and not ws.closed:
                    await ws.close()
            try:
                asyncio.run_coroutine_threadsafe(shut(), loop).result(timeout=3)
            except Exception:
                pass
            try:
                loop.call_soon_threadsafe(loop.stop)
            except RuntimeError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=5)
        p = self._proc
        if p is not None and p.poll() is None:
            p.terminate()
            try:
                p.wait(5)
            except subprocess.TimeoutExpired:
                p.kill()
        if self._profile:
            shutil.rmtree(self._profile, ignore_errors=True)
