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


def _check_body_tracking() -> str:
    """Skin match needs MediaPipe Pose (body points + outline) inside the built app."""
    from . import body
    from .samples import sample_face

    st = body.BodyStyler()
    try:
        st.process(sample_face())
        if not st.found:
            raise RuntimeError("No body found in the sample photo")
    finally:
        st.close()
    return "body tracking works"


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

    # fal.ai plug-in: WebRTC (aiortc) can make an offer with a video track, and frames convert
    import av
    import fal_client  # noqa: F401
    from aiortc import RTCPeerConnection

    from .engines.fal_lucy import _CameraTrack

    async def offer() -> int:
        pc = RTCPeerConnection()
        pc.addTrack(_CameraTrack())
        o = await pc.createOffer()
        await pc.setLocalDescription(o)
        n = len(pc.localDescription.sdp)
        await pc.close()
        return n
    n = asyncio.run(offer())
    av.VideoFrame.from_ndarray(np.zeros((72, 128, 3), np.uint8), format="rgb24").to_ndarray(format="rgb24")
    from .engines.full_look import PLATFORMS
    names = ", ".join(models.realtime(m).name for m, _ in PLATFORMS["decart"].models)
    return f"livekit video ok, Decart models {names}, fal WebRTC offer ok ({n} bytes)"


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


def _check_virtual_camera() -> str:
    """End-to-end: write a coloured picture into the OBS Virtual Camera, then open the
    camera like Zoom/Teams would (DirectShow) and check the same colour comes out."""
    import threading

    import cv2
    import numpy as np

    from .video_out import VirtualCamera

    colour_rgb = (200, 40, 160)
    w, h = 640, 480
    cam = VirtualCamera(w, h, 30)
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


def _check_avatar_parts() -> str:
    """AI avatar engines: the three adapters load, Anam's SDK is inside, tokens sign, keys encrypt."""
    import asyncio

    import anam  # noqa: F401
    from aiortc import RTCPeerConnection

    from .avatars import PROVIDERS
    from .avatars.livekit_token import make_token
    from .secure_store import SecureStore
    from cryptography.fernet import Fernet

    if set(PROVIDERS) != {"lemonslice", "anam", "did"}:
        raise RuntimeError(f"Unexpected avatar engines: {sorted(PROVIDERS)}")
    make_token("APIcheck", "c" * 32, "check", "room")
    st = SecureStore(Fernet.generate_key())
    assert st._f.decrypt(st._f.encrypt(b"k")) == b"k"

    async def recv_offer() -> None:                      # D-ID: answer side of a WebRTC call
        pc = RTCPeerConnection()
        pc.addTransceiver("video", direction="recvonly")
        await pc.setLocalDescription(await pc.createOffer())
        await pc.close()
    asyncio.run(recv_offer())
    return "LemonSlice, Anam AI and D-ID adapters loaded; Anam SDK " + anam.__version__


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
    ("body_tracking", _check_body_tracking),
    ("background", _check_background),
    ("full_look_parts", _check_full_look_parts),
    ("avatar_parts", _check_avatar_parts),
    ("xmax_link", _check_xmax_link),
    ("window", _check_window),
    ("licence", _check_licence),
]


def run(out_path: str | None, with_camera: bool = False) -> int:
    report: dict = {
        "frozen": bool(getattr(sys, "frozen", False)),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "checks": {},
    }
    ok = True
    checks = CHECKS + ([("virtual_camera", _check_virtual_camera)] if with_camera else [])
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
