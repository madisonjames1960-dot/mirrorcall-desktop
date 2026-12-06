"""MirrorCall Pro Pack: photo-real LivePortrait on THIS computer's NVIDIA graphics card.

The Pro Pack is an optional download (about 3 GB: a private Python, PyTorch with CUDA, LivePortrait
and its model files). It is kept OUT of the normal installer so everyone else gets a small, quick
install. Customers never install Python themselves: install_pro_pack.ps1 does everything.

How it runs: MirrorCall starts the same face server that Cloud Face uses, but privately on
127.0.0.1 (nothing leaves the computer, no access code, no hours). The Pro engine then talks to it
exactly like Cloud Face does, so the same tested code, safety checks and Standard fallback apply.

Folder (default %LOCALAPPDATA%\\MirrorCall\\pro_pack, override with MIRRORCALL_PRO_PACK):
    pack.json        {"version": 1, "python": "...", "app_dir": "...", "liveportrait_dir": "...", "env": {...}}
    python/          private Python with torch + LivePortrait's needs
    app/cloudface/   the face server (copied from MirrorCall)
    LivePortrait/    LivePortrait code + pretrained_weights/
"""
from __future__ import annotations

import atexit
import json
import logging
import os
import secrets
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Optional

log = logging.getLogger(__name__)
PACK_VERSION = 1
START_WAIT_S = 180          # loading the AI models the first time can take a while
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def pack_dir() -> Path:
    env = os.environ.get("MIRRORCALL_PRO_PACK")
    if env:
        return Path(env)
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".local" / "share")
    return Path(base) / "MirrorCall" / "pro_pack"


def _resolve(root: Path, p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else root / q


def read_manifest(root: Optional[Path] = None) -> Optional[dict]:
    root = root or pack_dir()
    try:
        m = json.loads((root / "pack.json").read_text(encoding="utf-8-sig"))   # Windows PowerShell adds a BOM
    except (OSError, ValueError):
        return None
    return m if isinstance(m, dict) else None


def problem(root: Optional[Path] = None) -> Optional[str]:
    """None if the Pro Pack is installed and complete, else a plain-language reason."""
    root = root or pack_dir()
    m = read_manifest(root)
    if m is None:
        return "The Pro Pack is not installed."
    if int(m.get("version", 0)) != PACK_VERSION:
        return "The Pro Pack is from another MirrorCall version. Install it again."
    py = _resolve(root, m.get("python", ""))
    app = _resolve(root, m.get("app_dir", ""))
    if not py.is_file():
        return "The Pro Pack is damaged (its Python is missing). Install it again."
    if not (app / "cloudface" / "server.py").is_file():
        return "The Pro Pack is damaged (the face server is missing). Install it again."
    lp = m.get("liveportrait_dir")
    if lp and not (_resolve(root, lp) / "pretrained_weights" / "liveportrait" / "base_models").is_dir():
        return "The Pro Pack is damaged (model files are missing). Install it again."
    return None


def installed() -> bool:
    return problem() is None


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class ProServer:
    """Starts and watches the private face server. One per app; reused by sessions and tests."""

    def __init__(self, root: Optional[Path] = None):
        self.root = root or pack_dir()
        self.proc: Optional[subprocess.Popen] = None
        self.port = 0
        self.secret = ""
        self.error: Optional[str] = None
        self.info: dict = {}
        self._lock = threading.Lock()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def ensure(self, wait_s: float = START_WAIT_S) -> None:
        """Start the server if needed and wait until its models are loaded. Raises RuntimeError."""
        with self._lock:
            if self.running and self._healthy():
                return
            self.stop()
            why = problem(self.root)
            if why:
                raise RuntimeError(why)
            m = read_manifest(self.root)
            py = _resolve(self.root, m["python"])
            app = _resolve(self.root, m["app_dir"])
            self.port = _free_port()
            self.secret = secrets.token_urlsafe(32)          # new every start; never stored
            env = dict(os.environ)
            for k in ("PYTHONHOME", "PYTHONPATH"):            # never mix with another Python
                env.pop(k, None)
            env.update({str(k): str(v) for k, v in (m.get("env") or {}).items()})
            env.update({"CLOUDFACE_SECRET": self.secret, "HOST": "127.0.0.1", "PORT": str(self.port),
                        "MAX_SESSIONS": "1", "IDLE_STOP_MIN": "0", "CLOUDFACE_SMOOTH": "1",
                        "CLOUDFACE_USAGE": str(self.root / "usage.json"), "PYTHONUNBUFFERED": "1"})
            if m.get("liveportrait_dir"):
                env["LIVEPORTRAIT_DIR"] = str(_resolve(self.root, m["liveportrait_dir"]))
            logf = open(self.root / "server.log", "w", encoding="utf-8", errors="replace")
            try:
                self.proc = subprocess.Popen([str(py), "-m", "cloudface.server"], cwd=str(app), env=env,
                                             stdout=logf, stderr=subprocess.STDOUT, creationflags=_NO_WINDOW)
            except OSError as e:
                logf.close()
                raise RuntimeError(f"Could not start the Pro engine: {e}")
            logf.close()
            t0 = time.time()
            while time.time() - t0 < wait_s:
                if self.proc.poll() is not None:
                    raise RuntimeError("The Pro engine stopped while starting. " + self.last_log_line())
                if self._healthy():
                    return
                time.sleep(0.5)
            self.stop()
            raise RuntimeError("The Pro engine took too long to start.")

    def _healthy(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.url}/health", timeout=2) as r:
                self.info = json.loads(r.read().decode())
                return bool(self.info.get("ok"))
        except Exception:
            return False

    def last_log_line(self) -> str:
        try:
            lines = [l.strip() for l in (self.root / "server.log").read_text(errors="replace").splitlines() if l.strip()]
        except OSError:
            return ""
        # the most useful line is usually the last error
        for l in reversed(lines):
            if "Error" in l or "error" in l:
                return l[-300:]
        return lines[-1][-300:] if lines else ""

    def access_code(self):
        """A code for the private server (same format Cloud Face uses), made fresh in memory."""
        from cloudface.codes import make_code, parse_code
        return parse_code(make_code(self.secret, self.url, "this computer", 1e6, 3650))

    def stop(self) -> None:
        p, self.proc = self.proc, None
        if p is not None and p.poll() is None:
            p.terminate()
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.kill()


_server: Optional[ProServer] = None


def server() -> ProServer:
    global _server
    if _server is None:
        _server = ProServer()
        atexit.register(_server.stop)
    return _server


def install_command(app_dir: Optional[Path] = None, cpu: bool = False) -> list:
    """The command that installs the Pro Pack (opens its own window with progress)."""
    app_dir = app_dir or (Path(sys.executable).parent if getattr(sys, "frozen", False)
                          else Path(__file__).resolve().parents[1])
    script = app_dir / "pro_pack" / "install_pro_pack.ps1"
    cmd = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script),
           "-Dest", str(pack_dir()), "-AppDir", str(app_dir)]
    if cpu:
        cmd.append("-Cpu")
    return cmd
