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
    import pyvirtualcam  # noqa: F401
    import scipy.signal  # noqa: F401
    import scipy.spatial  # noqa: F401
    import sounddevice  # noqa: F401
    from cryptography.fernet import Fernet

    Fernet(Fernet.generate_key()).encrypt(b"ok")
    return f"opencv {cv2.__version__}"


def _check_face_tracking() -> str:
    from . import tracking
    from .benchmark import sample_face

    img = sample_face()
    lm = tracking.detect_once(img)
    if lm is None:
        raise RuntimeError("No face found in the sample photo")
    if len(lm) != 478:
        raise RuntimeError(f"Expected 478 face points, got {len(lm)}")
    return f"{len(lm)} face points found"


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
    missing = [n for n in ("sample_face.jpg", "cloud_mask.png") if not (assets / n).exists()]
    if missing:
        raise RuntimeError(f"Missing bundled files: {missing}")
    return "bundled files present"


def _check_virtual_camera() -> str:
    """Opens the OBS Virtual Camera and sends it frames (needs OBS installed on Windows)."""
    import numpy as np

    from .video_out import VirtualCamera

    cam = VirtualCamera(640, 480, 30)
    if not cam.start():
        raise RuntimeError(cam.error or "virtual camera did not start")
    try:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[:, :, 2] = 200
        for _ in range(10):
            cam.send(frame)
        if not cam.running:
            raise RuntimeError(cam.error or "virtual camera stopped while sending")
        return f"sent 10 frames to '{cam.device_name}'"
    finally:
        cam.stop()


CHECKS: list[tuple[str, Callable[[], str]]] = [
    ("imports", _check_imports),
    ("assets", _check_assets),
    ("face_tracking", _check_face_tracking),
    ("window", _check_window),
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
