"""Built-in updates: MirrorCall checks for a newer version and installs it with one click.

Where updates come from
- Every released version is a GitHub Release of this app's public repository, made by the build
  machine after all tests pass. Each release holds the installer and update.json (version, file name,
  size, SHA-256).
- MirrorCall reads update.json only over HTTPS from this repository's releases, and downloads only
  from GitHub's own servers; any other address is refused.

What happens on "Update now"
1. Read update.json from the newest release.
2. Download the installer and check its size and SHA-256 match update.json exactly.
3. Run it (Windows asks once for permission), close MirrorCall; the installer reopens it.
Your licence key, twins, settings and saved keys live in your user folder (paths.data_dir), which the
installer never touches, so they stay as they are.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from . import __version__
from .paths import data_dir

log = logging.getLogger(__name__)

REPO = "madisonjames1960-dot/mirrorcall-desktop"
LATEST_BASE = f"https://github.com/{REPO}/releases/latest/download/"
DOWNLOAD_PREFIX = f"https://github.com/{REPO}/releases/download/"
# GitHub sends release downloads on to its file servers; nothing else is followed.
GITHUB_HOSTS = {"github.com", "objects.githubusercontent.com", "release-assets.githubusercontent.com"}
MANIFEST = "update.json"
TIMEOUT_S = 20


class UpdateError(Exception):
    """A plain-words reason the update could not go ahead."""


@dataclass
class UpdateInfo:
    version: str
    file: str
    url: str
    sha256: str
    size: int
    notes: str = ""

    @property
    def size_mb(self) -> int:
        return round(self.size / 2 ** 20)


# ---------- versions ----------
def parse_version(v: str) -> tuple:
    m = re.fullmatch(r"v?(\d+)\.(\d+)\.(\d+)", (v or "").strip())
    if not m:
        raise UpdateError(f"Not a version: {v!r}")
    return tuple(int(x) for x in m.groups())


def _local_test() -> bool:
    """Tests on the build machine point MirrorCall at a small server on this computer."""
    base = os.environ.get("MIRRORCALL_UPDATE_BASE", "")
    return urllib.parse.urlsplit(base).hostname == "127.0.0.1"


def current_version() -> str:
    # Only the build machine's update test may pretend to be an older version (to prove old -> new).
    if _local_test() and os.environ.get("MIRRORCALL_TEST_VERSION"):
        return os.environ["MIRRORCALL_TEST_VERSION"]
    return __version__


def base_url() -> str:
    return os.environ["MIRRORCALL_UPDATE_BASE"] if _local_test() else LATEST_BASE


def _allowed(url: str) -> bool:
    u = urllib.parse.urlsplit(url)
    if _local_test() and u.scheme == "http" and u.hostname == "127.0.0.1":
        return True
    return u.scheme == "https" and u.hostname in GITHUB_HOSTS


# ---------- reading ----------
class _GuardedRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _allowed(newurl):
            raise UpdateError("The update download was sent somewhere unexpected, so it was stopped.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open(url: str, timeout: float = TIMEOUT_S):
    if not _allowed(url):
        raise UpdateError("The update address is not MirrorCall's own.")
    opener = urllib.request.build_opener(_GuardedRedirects)
    req = urllib.request.Request(url, headers={"User-Agent": f"MirrorCall/{__version__}"})
    return opener.open(req, timeout=timeout)


def _get(url: str, limit: int = 64 * 1024) -> bytes:
    with _open(url) as r:
        data = r.read(limit + 1)
    if len(data) > limit:
        raise UpdateError("The update information is too large.")
    return data


def read_manifest(data: bytes) -> UpdateInfo:
    try:
        d = json.loads(data)
        info = UpdateInfo(version=str(d["version"]), file=str(d["file"]), url=str(d["url"]),
                          sha256=str(d["sha256"]).lower(), size=int(d["size"]), notes=str(d.get("notes", "")))
        parse_version(info.version)
    except (ValueError, KeyError, TypeError, UpdateError):
        raise UpdateError("The update information is damaged.") from None
    if not re.fullmatch(r"MirrorCall-Setup-\d+\.\d+\.\d+\.exe", info.file) or not re.fullmatch(r"[0-9a-f]{64}",
                                                                                                    info.sha256):
        raise UpdateError("The update information is damaged.")
    if not 0 < info.size < 2 * 2 ** 30:
        raise UpdateError("The update information is damaged.")
    if not (_local_test() and _allowed(info.url)) and not info.url.startswith(DOWNLOAD_PREFIX):
        raise UpdateError("The update address is not MirrorCall's own.")
    return info


def check(timeout: float = TIMEOUT_S) -> Optional[UpdateInfo]:
    """The newer version, or None when this one is the newest. Raises UpdateError on trouble."""
    base = base_url()
    try:
        data = _get(base + MANIFEST)
    except UpdateError:
        raise
    except urllib.error.HTTPError as e:
        if e.code == 404:                       # no release published yet
            return None
        raise UpdateError("Could not check for updates. Try again later.") from None
    except Exception:
        raise UpdateError("Could not check for updates. Check your internet and try again.") from None
    info = read_manifest(data)
    if parse_version(info.version) <= parse_version(current_version()):
        return None
    return info


# ---------- downloading ----------
def updates_dir() -> Path:
    d = data_dir() / "updates"
    d.mkdir(parents=True, exist_ok=True)
    return d


def download(info: UpdateInfo, progress: Optional[Callable[[int, int], None]] = None) -> Path:
    """Downloads the installer and proves it is exactly the released one (size + SHA-256)."""
    target = updates_dir() / info.file
    part = target.with_suffix(".part")
    target.unlink(missing_ok=True)                  # never leave an older copy that could be run by mistake
    h = hashlib.sha256()
    got = 0
    try:
        with _open(info.url, timeout=60) as r, open(part, "wb") as f:
            while True:
                chunk = r.read(1024 * 1024)
                if not chunk:
                    break
                got += len(chunk)
                if got > info.size:
                    raise UpdateError("The update download is bigger than expected, so it was not used.")
                h.update(chunk)
                f.write(chunk)
                if progress:
                    progress(got, info.size)
    except UpdateError:
        part.unlink(missing_ok=True)
        raise
    except Exception:
        part.unlink(missing_ok=True)
        raise UpdateError("The update download stopped. Check your internet and try again.") from None
    if got != info.size or h.hexdigest() != info.sha256:
        part.unlink(missing_ok=True)
        raise UpdateError("The update download does not match the released one, so it was not used.")
    target.unlink(missing_ok=True)
    part.rename(target)
    return target


def clean_old_downloads(keep: Optional[str] = None) -> None:
    for f in updates_dir().iterdir():
        if f.name != keep:
            try:
                f.unlink()
            except OSError:
                pass


# ---------- installing ----------
def installer_args(log_path: Path, relaunch: bool = True, very_silent: bool = False) -> list:
    return ["/VERYSILENT" if very_silent else "/SILENT", "/SUPPRESSMSGBOXES", "/NORESTART",
            "/CLOSEAPPLICATIONS", f"/LOG={log_path}", f"/relaunch={1 if relaunch else 0}"]


def run_installer(path: Path, relaunch: bool = True, wait: bool = False, very_silent: bool = False) -> int:
    """Starts the installer. It asks Windows for administrator rights itself (one Yes from the user), and
    reopens MirrorCall as the normal user afterwards. With wait=True it waits for it to finish and returns
    its exit code; otherwise returns 0 once it has started."""
    if sys.platform != "win32":
        raise UpdateError("Updates install on Windows only.")
    import ctypes
    from ctypes import wintypes
    log_path = updates_dir() / "install.log"
    params = " ".join(f'"{a}"' for a in installer_args(log_path, relaunch, very_silent))

    class SHELLEXECUTEINFOW(ctypes.Structure):
        _fields_ = [("cbSize", wintypes.DWORD), ("fMask", ctypes.c_ulong), ("hwnd", wintypes.HWND),
                    ("lpVerb", wintypes.LPCWSTR), ("lpFile", wintypes.LPCWSTR), ("lpParameters", wintypes.LPCWSTR),
                    ("lpDirectory", wintypes.LPCWSTR), ("nShow", ctypes.c_int), ("hInstApp", wintypes.HINSTANCE),
                    ("lpIDList", ctypes.c_void_p), ("lpClass", wintypes.LPCWSTR), ("hkeyClass", wintypes.HKEY),
                    ("dwHotKey", wintypes.DWORD), ("hIconOrMonitor", wintypes.HANDLE),
                    ("hProcess", wintypes.HANDLE)]
    sei = SHELLEXECUTEINFOW()
    sei.cbSize = ctypes.sizeof(sei)
    sei.fMask = 0x00000040 | 0x00000400            # SEE_MASK_NOCLOSEPROCESS | SEE_MASK_FLAG_NO_UI
    sei.lpVerb = None                              # "open": the installer elevates itself, so MirrorCall
                                                   # reopens as you afterwards, not as administrator
    sei.lpFile = str(path)
    sei.lpParameters = params
    sei.nShow = 1
    if not ctypes.windll.shell32.ShellExecuteExW(ctypes.byref(sei)):
        err = ctypes.GetLastError()
        if err == 1223:                             # the user said No to Windows' question
            raise UpdateError("The update was cancelled. Press Update now again when you are ready.")
        raise UpdateError(f"The update could not start (Windows error {err}).")
    if not wait:
        if sei.hProcess:
            ctypes.windll.kernel32.CloseHandle(sei.hProcess)
        return 0
    ctypes.windll.kernel32.WaitForSingleObject(sei.hProcess, 0xFFFFFFFF)
    code = wintypes.DWORD()
    ctypes.windll.kernel32.GetExitCodeProcess(sei.hProcess, ctypes.byref(code))
    ctypes.windll.kernel32.CloseHandle(sei.hProcess)
    return int(code.value)


# ---------- remembering ----------
def _state_path() -> Path:
    return data_dir() / "updates.json"


def last_check() -> dict:
    try:
        return json.loads(_state_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def remember(result: dict) -> None:
    try:
        _state_path().write_text(json.dumps(dict(result, at=time.time())), encoding="utf-8")
    except OSError:
        pass


# ---------- command line (build machine test) ----------
def cli_update_now(out: Optional[str] = None) -> int:
    """MirrorCall.exe --update-now [result.json]: check, download, verify and install, waiting for the
    installer. Used by the build machine to prove the update path end to end."""
    res = {"from": current_version()}
    try:
        info = check()
        if info is None:
            res.update(ok=True, result="already the newest")
        else:
            res.update(to=info.version, size=info.size)
            path = download(info)
            res["verified"] = True
            relaunch = os.environ.get("MIRRORCALL_TEST_RELAUNCH", "0") == "1"
            res["installer_exit"] = run_installer(path, relaunch=relaunch, wait=True, very_silent=True)
            res.update(ok=res["installer_exit"] == 0, result="installed" if res["installer_exit"] == 0 else "failed")
    except UpdateError as e:
        res.update(ok=False, result=str(e))
    text = json.dumps(res, indent=2)
    if out:
        Path(out).write_text(text, encoding="utf-8")
    print(text)
    return 0 if res.get("ok") else 1
