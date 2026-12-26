"""Build-machine test of MirrorCall Camera from the source code (no packaged app needed).

    python tools/camera_test.py result.json

Uses the camera parts in MIRRORCALL_CAMERA_DIR (registered beforehand by the build). Starts the
camera the way MirrorCall does, sends a coloured picture and checks that apps opening the camera
(DirectShow like Zoom/Chrome; on Windows 11 also Media Foundation like Store apps) get that picture.
Also checks the waiting picture is shown when nothing is sent, and that the camera goes away cleanly.
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mirrorcall import mirror_camera as mc  # noqa: E402
from mirrorcall import selfcheck  # noqa: E402


def waiting_shown() -> str:
    import cv2

    cam = mc.MirrorCamera()
    if not cam.start():
        raise RuntimeError(cam.error)
    try:
        want = mc.waiting_picture().reshape(-1, 3).mean(axis=0)
        apis = [("DirectShow", cv2.CAP_DSHOW)] + ([("Media Foundation", cv2.CAP_MSMF)] if cam.backend == "mf" else [])
        found = selfcheck._find_colour(tuple(float(c) for c in want), apis, seconds_each=8.0)
        if not found:
            raise RuntimeError("the waiting picture did not show")
        return "; ".join(f"{a} camera {i} {size}" for a, i, _, size in found)
    finally:
        cam.stop()


def main() -> int:
    out = sys.argv[1] if len(sys.argv) > 1 else "camera-test.json"
    report = {"windows_build": mc.windows_build(), "backend": mc.backend_for_this_pc(), "checks": {}}
    ok = True
    for name, fn in [("live_picture", selfcheck._check_mirrorcall_camera), ("waiting_picture", waiting_shown)]:
        t = time.perf_counter()
        try:
            report["checks"][name] = {"ok": True, "detail": fn()}
        except Exception as e:
            ok = False
            report["checks"][name] = {"ok": False, "detail": f"{type(e).__name__}: {e}",
                                      "trace": traceback.format_exc(limit=6)}
        report["checks"][name]["seconds"] = round(time.perf_counter() - t, 1)
    report["ok"] = ok
    Path(out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
