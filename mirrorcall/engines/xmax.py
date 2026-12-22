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


def find_browsers() -> List[str]:
    """Every usable browser, best first: Microsoft Edge (built into Windows 10/11), then Google Chrome.
    MIRRORCALL_BROWSER overrides."""
    env = os.environ.get("MIRRORCALL_BROWSER", "").strip()
    if env:
        return [env] if Path(env).exists() or shutil.which(env) else []
    out: List[str] = []

    def add(p):
        if p and str(p) not in out:
            out.append(str(p))
    if sys.platform == "win32":
        edges = [p for p in _windows_candidates() if p.exists() and p.name == "msedge.exe"]
        chromes = [p for p in _windows_candidates() if p.exists() and p.name == "chrome.exe"]
        for p in edges + chromes:
            add(p)
    for name in ("msedge", "microsoft-edge", "google-chrome", "google-chrome-stable", "chromium",
                 "chromium-browser", "chrome"):
        add(shutil.which(name))
    if sys.platform == "darwin":
        for p in ("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
                  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"):
            if Path(p).exists():
                add(p)
    return out


def find_browser() -> Optional[str]:
    found = find_browsers()
    return found[0] if found else None


# How the page is opened. Some PCs refuse the first way (an old browser, a company rule, a graphics
# driver), so MirrorCall tries the next one before giving up. The last way is a normal window parked
# off the screen, for PCs where a company rule turns hidden mode off.
LAUNCH_MODES = (
    ("hidden", ["--headless=new"]),
    ("hidden, older mode, no graphics card", ["--headless", "--disable-gpu"]),
    ("window off the screen", ["--window-position=-2400,-2400", "--start-minimized"]),
)
PAGE_WAIT_S = 25.0      # how long one way may take to open the page
GONE_WAIT_S = 3.0       # after the first browser process ends, how long to look for one it handed over to


def browser_flags(user_dir: str, url: str, mode=("--headless=new",)) -> List[str]:
    mode = list(mode)
    tail = [f"--app={url}"] if "--window-position=-2400,-2400" in mode else [url]
    return mode + [f"--user-data-dir={user_dir}", "--no-first-run", "--no-default-browser-check",
                   "--disable-extensions", "--disable-sync", "--disable-default-apps", "--mute-audio",
                   "--disable-background-networking", "--disable-component-update", "--no-pings",
                   "--autoplay-policy=no-user-gesture-required", "--disable-background-timer-throttling",
                   "--disable-renderer-backgrounding", "--disable-backgrounding-occluded-windows",
                   "--enable-logging=stderr", "--v=0", "--window-size=1280,720"] + tail


# ---------- the log you can send ----------
def browser_log_file() -> Path:
    from ..paths import data_dir
    return data_dir() / "full-look-browser.log"


def browser_version(exe: str) -> str:
    """Edge/Chrome keep their version as a folder next to the program (for example 131.0.2903.112)."""
    try:
        import re
        vers = [d.name for d in Path(exe).parent.iterdir() if d.is_dir() and re.fullmatch(r"\d+(\.\d+){3}", d.name)]
        return max(vers, key=lambda v: [int(x) for x in v.split(".")]) if vers else "unknown"
    except OSError:
        return "unknown"


def _is_admin() -> str:
    if sys.platform != "win32":
        return "n/a"
    try:
        import ctypes
        return "yes" if ctypes.windll.shell32.IsUserAnAdmin() else "no"
    except Exception:
        return "unknown"


def _edge_policy() -> str:
    """A company rule can turn Edge's hidden mode off (policy HeadlessModeEnabled)."""
    if sys.platform != "win32":
        return "n/a"
    try:
        import winreg
        for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
            try:
                with winreg.OpenKey(hive, r"SOFTWARE\Policies\Microsoft\Edge") as k:
                    v, _ = winreg.QueryValueEx(k, "HeadlessModeEnabled")
                    return f"HeadlessModeEnabled={v}"
            except OSError:
                continue
        return "none set"
    except Exception:
        return "unknown"


def _exit_words(code) -> str:
    if code is None:
        return "still running"
    known = {0: "closed normally", 1: "general error", 21: "handed over to another copy of the browser",
             -1073741819: "crashed", 3221225477: "crashed", -1073741515: "a file it needs is missing",
             3221225781: "a file it needs is missing"}
    return f"code {code} ({known.get(code, 'unknown')})"


def _procs_with(marker: str) -> list:
    """Browser processes started with our throw-away profile (also ones the first process handed over to)."""
    try:
        import psutil
    except ImportError:
        return []
    out = []
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            if any(marker in (a or "") for a in (p.info.get("cmdline") or [])):
                out.append(p)
        except Exception:
            continue
    return out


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
                 launch: bool = True, no_input_stop_s: float = 15.0, modes=LAUNCH_MODES):
        self.api_key, self.ref = api_key, ref_jpeg
        self.modes = modes                      # the ways to open the page, tried in order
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
        self._notes: List[str] = []
        self.attempts: List[str] = []           # one line per way tried (for tests and the log)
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
        self._note(f"MirrorCall Full Look (Xmax) test, {time.strftime('%Y-%m-%d %H:%M:%S')}")
        self._thread = threading.Thread(target=self._run, daemon=True, name="full-look-xmax")
        self._thread.start()
        if not self._listening.wait(10):
            self._fail_start("Full Look (Xmax) could not open its private link on this computer.")
        if self.connect_error:
            self._fail_start(self.connect_error)
        if self.launch:
            try:
                self._open_page()
            except EngineUnavailable as e:
                self._fail_start(str(e))
        t_end = time.time() + timeout
        while time.time() < t_end and not self._started.is_set() and not self.connect_error:
            time.sleep(0.05)
        if not self._started.is_set() and not self.connect_error:
            self.connect_error = "Xmax did not answer in time. Check your internet and try again."
        if self.connect_error:
            self._note(f"Result: {self.connect_error}")
            self._fail_start(self.connect_error)
        self._note("Result: Xmax started.")
        self._write_log()

    def _fail_start(self, msg: str):
        self.connect_error = msg
        self.close()
        raise EngineUnavailable(msg)

    # --- opening the page in a browser ---
    def _note(self, text: str) -> None:
        text = text.replace(self.token, "***") if self.token else text
        if self.api_key:
            text = text.replace(self.api_key, "***")
        self._notes.append(text)
        log.info("full look browser: %s", text)

    def _write_log(self) -> None:
        try:
            browser_log_file().write_text("\n".join(self._notes) + "\n", encoding="utf-8")
        except OSError:
            pass

    def _profiles_root(self) -> Path:
        from ..paths import data_dir
        root = data_dir() / "xmax-browser"
        root.mkdir(parents=True, exist_ok=True)
        for old in root.iterdir():                      # left behind by a crash more than a day ago
            try:
                if old.is_dir() and time.time() - old.stat().st_mtime > 86400:
                    shutil.rmtree(old, ignore_errors=True)
            except OSError:
                pass
        return root

    def _open_page(self) -> None:
        browsers = [self.browser] if self.browser else find_browsers()
        if not browsers:
            self._note("No Microsoft Edge or Google Chrome found.")
            self._write_log()
            raise EngineUnavailable("Full Look (Xmax) needs Microsoft Edge or Google Chrome on this computer.")
        import platform
        self._note(f"Windows: {platform.platform()} | admin: {_is_admin()} | Edge rules: {_edge_policy()}")
        for b in browsers:
            self._note(f"Browser found: {b} (version {browser_version(b)})")
        hidden = [m for m in self.modes if "--window-position=-2400,-2400" not in m[1]]
        shown = [m for m in self.modes if m not in hidden]
        plan = [(b, m) for b in browsers for m in hidden] + [(browsers[0], m) for m in shown]
        for exe, (name, flags) in plan:
            if self._try_browser(exe, name, flags):
                return
        self._write_log()
        raise EngineUnavailable("The hidden browser for Full Look (Xmax) would not open on this computer. "
                                "Press Open log and send me the file.")

    def _try_browser(self, exe: str, name: str, flags) -> bool:
        """Opens the page one way. True once the page has joined the private link."""
        root = self._profiles_root()
        self._profile = tempfile.mkdtemp(prefix="mirrorcall-xmax-", dir=str(root))
        marker = Path(self._profile).name
        err_path = root / f"{marker}.txt"
        kw = {}
        if sys.platform == "win32":
            kw["creationflags"] = 0x08000000          # CREATE_NO_WINDOW
        line = f"Try: {Path(exe).name}, {name}"
        t0 = time.time()
        try:
            with open(err_path, "wb") as err:
                self._proc = subprocess.Popen([exe] + browser_flags(self._profile, self.url, flags),
                                              stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                              stderr=err, **kw)
        except OSError as e:
            self.attempts.append(f"{line}: could not start ({e})")
            self._note(self.attempts[-1])
            self._cleanup_browser(err_path)
            return False
        gone_since = None
        handed = False
        while time.time() - t0 < PAGE_WAIT_S:
            if self._ws is not None or self.connect_error:
                self.attempts.append(f"{line}: page opened after {time.time() - t0:.1f} s")
                self._note(self.attempts[-1])
                if handed:
                    self._note("(the first browser process handed over to another one; that is fine)")
                self._note_err(err_path, only_errors=True)
                return True
            if self._proc.poll() is not None:
                others = [p for p in _procs_with(marker) if p.pid != self._proc.pid]
                if others:
                    handed, gone_since = True, None
                else:
                    gone_since = gone_since or time.time()
                    if time.time() - gone_since > GONE_WAIT_S:
                        break
            time.sleep(0.1)
        code = self._proc.poll()
        why = (f"browser stopped after {time.time() - t0:.1f} s, {_exit_words(code)}" if code is not None
               else f"browser running but the page did not open in {PAGE_WAIT_S:.0f} s")
        self.attempts.append(f"{line}: {why}")
        self._note(self.attempts[-1])
        self._note_err(err_path)
        self._cleanup_browser(err_path)
        return False

    def _note_err(self, err_path: Path, only_errors: bool = False) -> None:
        try:
            text = err_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return
        lines = [ln for ln in text.splitlines() if ln.strip()]
        if only_errors:
            lines = [ln for ln in lines if ":ERROR:" in ln or "FATAL" in ln or "CONSOLE" in ln]
        for ln in lines[-40:]:
            self._note("  browser says: " + ln[:400])

    def _cleanup_browser(self, err_path: Optional[Path] = None) -> None:
        p = self._proc
        marker = Path(self._profile).name if self._profile else None
        if p is not None and p.poll() is None:
            p.terminate()
            try:
                p.wait(5)
            except subprocess.TimeoutExpired:
                p.kill()
        if marker:
            procs = _procs_with(marker)
            for q in procs:
                try:
                    q.kill()
                except Exception:
                    pass
            if procs:
                try:
                    import psutil
                    psutil.wait_procs(procs, timeout=5)
                except Exception:
                    pass
        self._proc = None
        if self._profile:
            shutil.rmtree(self._profile, ignore_errors=True)
            self._profile = None
        if err_path is not None:
            try:
                err_path.unlink()
            except OSError:
                pass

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
            self._note(f"page error: {m.get('code', '')} {str(m.get('message', ''))[:300]}")
            text = friendly(str(m.get("code", "")), str(m.get("message", "")), m.get("apiCode", ""))
            if not self._started.is_set():
                self.connect_error = text
            else:
                self.on_error(text)
        elif t == "stopped":
            self._stopped.set()
        elif t == "log":
            self._note(f"page: {m.get('text')}")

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
        err = None
        if self._profile:
            err = Path(self._profile).parent / f"{Path(self._profile).name}.txt"
            if self.connect_error:
                self._note_err(err)
        self._cleanup_browser(err)
        if self.launch and self._notes:
            self._write_log()
