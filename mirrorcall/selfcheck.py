"""Self-check used by the automatic Windows build:  MirrorCall.exe --selfcheck result.json [--camera]

Proves the packaged program works on its own (no Python on the PC): every part loads,
face tracking finds the face in the sample photo, and a window can be created.
Writes a JSON report (the packaged app has no console) and exits 0 only if all pass.
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time
import traceback
from collections.abc import Callable
from pathlib import Path


def _check_imports() -> str:
    import aiohttp  # noqa: F401
    import cv2
    import mediapipe  # noqa: F401
    import numpy  # noqa: F401
    import psutil  # noqa: F401
    import scipy.signal  # noqa: F401
    import sounddevice  # noqa: F401
    from cryptography.fernet import Fernet

    Fernet(Fernet.generate_key()).encrypt(b"ok")
    return f"opencv {cv2.__version__}"


def _check_face_tracking() -> str:
    from . import tracking
    from .samples import sample_face

    img = sample_face()
    lm = tracking.detect_once(img)
    if lm is None:
        raise RuntimeError("No face found in the sample photo")
    if len(lm) != 478:
        raise RuntimeError(f"Expected 478 face points, got {len(lm)}")
    return f"{len(lm)} face points found"


def _check_background() -> str:
    """Your own background picture needs MediaPipe's selfie model inside the built app."""
    import numpy as np

    from .background import Backdrop, cover
    from .samples import sample_face

    frame = cover(sample_face(), 1280, 720)
    pic = np.zeros((720, 1280, 3), np.uint8)
    pic[:] = (20, 200, 60)                          # plain green background
    b = Backdrop()
    try:
        b.set_image(pic)
        out = b.apply(frame)
        if b.error:
            raise RuntimeError(b.error)
    finally:
        b.close()
    corner = out[:60, :60].reshape(-1, 3).mean(0)   # top corner is room, so it must now be green
    if not (corner[1] > 150 and corner[0] < 80):
        raise RuntimeError(f"background was not replaced (corner colour {corner.round()})")
    face = out[300:360, 610:670].astype(int) - frame[300:360, 610:670].astype(int)
    if abs(face).mean() > 12:
        raise RuntimeError("the person was covered by the background")
    return "background picture works"


def _check_full_look_parts() -> str:
    """Full Look needs LiveKit's native video library and Decart's connector inside the built app."""
    import asyncio

    import numpy as np
    from livekit import rtc
    from ._vendor.decart import models
    from ._vendor.decart.realtime import RealtimeClient  # noqa: F401

    async def make() -> None:
        src = rtc.VideoSource(1280, 720)
        rtc.LocalVideoTrack.create_video_track("check", src)
        img = np.zeros((720, 1280, 4), np.uint8)
        src.capture_frame(rtc.VideoFrame(1280, 720, rtc.VideoBufferType.RGBA, img.tobytes()))
    asyncio.run(make())

    from .engines.full_look import PLATFORMS
    names = ", ".join(models.realtime(m).name for m, _ in PLATFORMS["decart"].models)
    return f"livekit video ok, Decart models {names}"


def _check_window() -> str:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QLabel

    app = QApplication.instance() or QApplication([])
    label = QLabel("MirrorCall self-check")
    label.show()
    app.processEvents()
    label.close()
    return "window created"


def _check_assets() -> str:
    assets = Path(__file__).parent / "assets"
    missing = [n for n in ("sample_face.jpg",) if not (assets / n).exists()]
    if missing:
        raise RuntimeError(f"Missing bundled files: {missing}")
    return "bundled files present"


def _check_record() -> str:
    """Record a video: FFmpeg is there and makes a real MP4 (H.264 video + AAC voice)."""
    import tempfile

    import numpy as np

    from .recorder import Recorder, ffmpeg_exe

    exe = ffmpeg_exe()
    if not exe or not Path(exe).exists():
        raise RuntimeError("FFmpeg (for Record a video) is missing")

    class Mic:
        def __init__(self, cb):
            self.cb = cb

        def start(self):
            self.cb(np.zeros((48000, 1), np.int16))

        def stop(self):
            pass

        def close(self):
            pass
    with tempfile.TemporaryDirectory() as d:
        rec = Recorder((640, 360), 10, voice=True, out_dir=Path(d), mic_factory=Mic, ffmpeg=exe)
        rec.start()
        rec.push(np.full((360, 640, 3), 120, np.uint8))
        time.sleep(1.0)
        path = rec.stop()
        if path is None:
            raise RuntimeError(rec.error or "no video made")
        size = path.stat().st_size
    return f"MP4 made ({size} bytes) with {Path(exe).name}"


def _check_worlds() -> str:
    """Virtual Worlds: the scene pictures came with the app (copied from mirrorcall.site at build time)."""
    from . import worlds
    found = worlds.scenes()
    if not found:
        raise RuntimeError(f"no Virtual Worlds pictures in {worlds.worlds_dir()}")
    return f"{len(found)} scenes: " + ", ".join(s.key for s in found)


def _check_virtual_camera() -> str:
    """End-to-end: write a coloured picture into the OBS Virtual Camera, then open the
    camera like Zoom/Teams would (DirectShow) and check the same colour comes out."""
    import threading

    import cv2
    import numpy as np

    from .video_out import VirtualCamera

    colour_rgb = (200, 40, 160)
    w, h = 640, 480
    cam = VirtualCamera(w, h, 30, use_own=False)   # the OBS camera on its own
    if not cam.start():
        raise RuntimeError(cam.error or "virtual camera did not start")
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[:] = colour_rgb
    stop = threading.Event()

    def feed() -> None:
        while not stop.is_set():
            cam.send(frame)
            time.sleep(1 / 30)

    feeder = threading.Thread(target=feed, daemon=True)
    feeder.start()
    try:
        time.sleep(0.5)
        if not cam.running:
            raise RuntimeError(cam.error or "virtual camera stopped while sending")
        if sys.platform != "win32":
            return "frames sent (read-back test runs on Windows only)"
        seen = []
        for index in range(6):
            cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
            if not cap.isOpened():
                continue
            try:
                got = None
                for _ in range(40):  # give the driver time to pick up our frames
                    ok, img = cap.read()
                    if ok and img is not None:
                        got = img
                        mean_rgb = img.reshape(-1, 3).mean(axis=0)[::-1]
                        if np.abs(mean_rgb - colour_rgb).max() <= 25:
                            return (f"camera {index} shows MirrorCall's picture "
                                    f"(colour {tuple(int(c) for c in mean_rgb)}, {img.shape[1]}x{img.shape[0]})")
                    time.sleep(0.05)
                if got is not None:
                    seen.append((index, tuple(int(c) for c in got.reshape(-1, 3).mean(axis=0)[::-1])))
            finally:
                cap.release()
        raise RuntimeError(f"No camera showed MirrorCall's picture. Cameras seen (index, colour): {seen}")
    finally:
        stop.set()
        feeder.join(timeout=2)
        cam.stop()


def _find_colour(colour_rgb, apis, seconds_each: float = 6.0, indexes=range(8), tolerance: int = 25,
                 seen: list | None = None) -> list:
    """Open cameras like call apps do and return [(api name, index, mean colour, size)] for every
    camera that shows the given colour. Other cameras' last colours go into `seen`."""
    import cv2
    import numpy as np

    found = []
    for api_name, api in apis:
        for index in indexes:
            cap = cv2.VideoCapture(index, api)
            if not cap.isOpened():
                cap.release()
                continue
            try:
                end = time.monotonic() + seconds_each
                last = None
                while time.monotonic() < end:
                    ok, img = cap.read()
                    if ok and img is not None and img.size:
                        mean_rgb = img.reshape(-1, 3).mean(axis=0)[::-1]
                        last = (api_name, index, tuple(int(c) for c in mean_rgb), f"{img.shape[1]}x{img.shape[0]}")
                        if np.abs(mean_rgb - colour_rgb).max() <= tolerance:
                            found.append(last)
                            last = None
                            break
                    time.sleep(0.05)
                if last is not None and seen is not None:
                    seen.append(last)
            finally:
                cap.release()
    return found


def _check_mirrorcall_camera() -> str:
    """End-to-end: MirrorCall's own camera. Send a coloured picture, then open cameras the way call
    apps do (DirectShow like Zoom/Chrome, Media Foundation like Windows 11 and Store apps) and check
    the same colour comes out. OBS is not used."""
    import threading

    import cv2
    import numpy as np

    from . import mirror_camera as mc

    colour_rgb = (40, 200, 120)
    cam = mc.MirrorCamera()
    if not cam.start():
        raise RuntimeError(cam.error or "MirrorCall Camera did not start")
    frame = np.zeros((mc.HEIGHT, mc.WIDTH, 3), dtype=np.uint8)
    frame[:] = colour_rgb
    stop = threading.Event()

    def feed() -> None:
        while not stop.is_set():
            cam.send(frame)
            time.sleep(1 / 30)

    feeder = threading.Thread(target=feed, daemon=True)
    feeder.start()
    try:
        time.sleep(1.0)
        if sys.platform != "win32":
            return "pictures sent (read-back test runs on Windows only)"
        apis = [("DirectShow", cv2.CAP_DSHOW)]
        if cam.backend == "mf":
            apis.append(("Media Foundation", cv2.CAP_MSMF))
        others: list = []
        found = _find_colour(colour_rgb, apis, seen=others)
        if not found:
            raise RuntimeError(f"No camera showed MirrorCall Camera's picture ({cam.backend}). Seen: {others}")
        missing = [a for a, _ in apis if a not in {f[0] for f in found}]
        if missing:   # one more, slower try: Windows' camera service can take a moment to hand over
            time.sleep(2)
            found += _find_colour(colour_rgb, [x for x in apis if x[0] in missing], seconds_each=12.0, seen=others)
            missing = [a for a, _ in apis if a not in {f[0] for f in found}]
        if missing:
            raise RuntimeError(f"MirrorCall Camera's picture did not show through: {', '.join(missing)}. "
                               f"Found: {found}. Seen: {others}")
        # DirectShow apps (Zoom, Telegram, OBS) must get exact colours (BT.601, like webcams).
        for a, i, c, size in found:
            if a == "DirectShow" and max(abs(x - y) for x, y in zip(c, colour_rgb)) > 8:
                raise RuntimeError(f"Colours are off through DirectShow: sent {colour_rgb}, got {c}")
        kind = "Windows 11 camera" if cam.backend == "mf" else "DirectShow camera (Windows 10)"
        seen = "; ".join(f"{a} camera {i} {size} colour {c}" for a, i, c, size in found)
        used = " (a call app took pictures)" if cam.in_use() or cam.backend == "ds" else ""
        return f"{kind}: {seen}{used}"
    finally:
        stop.set()
        feeder.join(timeout=2)
        cam.stop()


def _check_licence() -> str:
    """Key check parts work in the built app: this PC's code, and a signed test key is accepted."""
    import base64
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
    from . import licence

    raw = licence._raw_machine_id()
    if sys.platform == "win32" and not raw.startswith("win:"):
        raise RuntimeError("Could not read Windows' machine ID")
    code = licence.computer_code()
    sk = Ed25519PrivateKey.generate()
    pub = base64.urlsafe_b64encode(sk.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)).decode()
    body = base64.urlsafe_b64encode(json.dumps({"v": 1, "i": "KSELFTST", "n": "self-check",
                                                "m": code, "e": 0, "t": 0}).encode()).decode().rstrip("=")
    sig = base64.urlsafe_b64encode(sk.sign(f"MCK1.{body}".encode())).decode().rstrip("=")
    licence.check_key(f"MCK1.{body}.{sig}", public_b64=pub)
    built_in = "ready" if licence._public_key() is not None else "NOT SET"
    return f"computer code {code}; seller key built in: {built_in}"


def run_xmax_link(browser: str, seconds: float = 20.0) -> str:
    """Full Look on Xmax, end to end on this PC with a stand-in for Xmax's SDK (no internet, no cost):
    MirrorCall -> hidden Edge/Chrome page -> SDK -> page -> MirrorCall. Returns what came back."""
    import shutil
    import time as _t

    import cv2
    import numpy as np

    from .engines.xmax import XmaxBackend
    from .engines.xmax_fake import write_fake_sdk

    sdk = write_fake_sdk()
    got = []
    errors = []
    ref = cv2.imencode(".jpg", np.full((64, 64, 3), 128, np.uint8))[1].tobytes()
    b = XmaxBackend("selfcheck-key-123", ref, got.append, lambda s: None, lambda s: None, errors.append,
                    model="x2.2", sdk_dir=sdk, browser=browser)
    try:
        b.start(seconds)
        img = np.zeros((720, 1280, 3), np.uint8)
        img[:, :640] = (255, 0, 0)                         # left half red, right half black
        t_end = _t.time() + seconds
        while _t.time() < t_end and len(got) < 5 and not errors:
            b.send(img)
            _t.sleep(1 / 30)
        if errors:
            raise RuntimeError(errors[0])
        if not got:
            raise RuntimeError("no pictures came back through the hidden browser")
        out = got[-1]
        left, right = out[:, : out.shape[1] // 2].mean((0, 1)), out[:, out.shape[1] // 2:].mean((0, 1))
        if not (left[0] < 80 and left[1] > 170 and right.min() > 170):   # colours turned around: cyan / white
            raise RuntimeError(f"picture came back wrong: left {left.round()}, right {right.round()}")
        ua = str(b.hello.get("userAgent", ""))
        return f"{len(got)} pictures back through {ua.split(')')[-1].strip()[:60] or 'the browser'}"
    finally:
        b.close()
        shutil.rmtree(sdk, ignore_errors=True)


def _check_xmax_link() -> str:
    """Xmax plug-in: the bundled SDK is untouched, and if Edge/Chrome is here, the hidden-browser link works."""
    from .engines.full_look import PLATFORMS
    from .engines.xmax import find_browser, sdk_ok

    if "xmax" not in PLATFORMS:
        raise RuntimeError("Xmax is missing from the Full Look platforms")
    detail = sdk_ok()
    browser = find_browser()
    if not browser:
        return detail + "; no Edge/Chrome on this PC, live link not tried"
    return detail + "; " + run_xmax_link(browser)


CHECKS: list[tuple[str, Callable[[], str]]] = [
    ("imports", _check_imports),
    ("assets", _check_assets),
    ("face_tracking", _check_face_tracking),
    ("background", _check_background),
    ("full_look_parts", _check_full_look_parts),
    ("xmax_link", _check_xmax_link),
    ("window", _check_window),
    ("licence", _check_licence),
    ("record", _check_record),
]
# only in the built app (the pictures are copied in by the Windows build): MIRRORCALL_CHECK_WORLDS=1
if os.environ.get("MIRRORCALL_CHECK_WORLDS") == "1" or getattr(sys, "frozen", False):
    CHECKS.append(("worlds", _check_worlds))


def run(out_path: str | None, with_camera: bool = False) -> int:
    report: dict = {
        "frozen": bool(getattr(sys, "frozen", False)),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "checks": {},
    }
    ok = True
    checks = CHECKS
    if with_camera:
        # MirrorCall Camera, and the OBS Virtual Camera that MirrorCall-Setup still installs.
        checks = checks + [("mirrorcall_camera", _check_mirrorcall_camera),
                           ("virtual_camera", _check_virtual_camera)]
    for name, fn in checks:
        start = time.perf_counter()
        try:
            detail = fn()
            report["checks"][name] = {"ok": True, "detail": detail}
        except Exception as exc:  # report every failure, keep going
            ok = False
            report["checks"][name] = {
                "ok": False,
                "detail": f"{type(exc).__name__}: {exc}",
                "trace": traceback.format_exc(limit=5),
            }
        report["checks"][name]["seconds"] = round(time.perf_counter() - start, 2)
    report["ok"] = ok
    text = json.dumps(report, indent=2)
    if out_path:
        Path(out_path).write_text(text, encoding="utf-8")
    elif sys.stdout is not None:
        print(text)
    return 0 if ok else 1
