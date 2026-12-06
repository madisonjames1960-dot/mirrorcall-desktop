"""End-to-end check of the Pro engine with the REAL LivePortrait model:  MirrorCall.exe --pro-check out.json

Used by the automatic Windows build after installing the Pro Pack (processor-only version, since
build machines have no NVIDIA card) and available on a customer's PC for support. It starts the
private face server, animates the bundled sample face with head motion, and checks that real
twin faces come back and still look like a face. Saves pro-check.jpg (sample frames) next to the
report. Speed on a processor is NOT meaningful; on an NVIDIA card it is.
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np


def run(out_path: str = "pro-check.json", frames: int = 6) -> int:
    report = {"ok": False, "frozen": bool(getattr(sys, "frozen", False)), "steps": {}}
    out = Path(out_path)
    try:
        from . import pro_pack, tracking
        from .benchmark import driver_frames, sample_face
        from .engines import EngineParams
        from .engines.pro_local import ProLocalEngine
        report["pack"] = str(pro_pack.pack_dir())
        report["pack_problem"] = pro_pack.problem()
        t = time.perf_counter()
        eng = ProLocalEngine()
        report["steps"]["server_start_s"] = round(time.perf_counter() - t, 1)
        report["server"] = pro_pack.server().info
        eng.STALL_S = 600.0                    # a processor needs seconds per frame; don't give up
        img = sample_face()
        ref = tracking.detect_once(img)
        t = time.perf_counter()
        eng.load_reference(img, ref)
        report["steps"]["photo_upload_s"] = round(time.perf_counter() - t, 1)
        eng.set_neutral(ref)
        tracker = tracking.FaceTracker()
        drivers = [(f, tracker.process(f)) for f in driver_frames(img, 24)][::4][:frames]
        tracker.close()
        shots, times = [], []
        for f, lm in drivers:
            before = eng.client.received
            t = time.perf_counter()
            eng.feed_camera(f, lm)
            while eng.client.received == before and time.perf_counter() - t < 300:
                if eng.client.dead:
                    raise RuntimeError(eng.client.error)
                time.sleep(0.05)
            times.append(time.perf_counter() - t)
            shots.append(eng.render(lm, EngineParams()))
        eng.close()
        pro_pack.server().stop()
        faces = [tracking.detect_once(s) is not None for s in shots]
        changed = float(np.mean([np.abs(s.astype(int) - img_resized(img, s).astype(int)).mean() for s in shots]))
        report["steps"].update({"frames_back": len(shots), "seconds_per_frame": [round(x, 2) for x in times],
                                "faces_detected_in_output": faces, "mean_change_vs_photo": round(changed, 2)})
        strip = np.hstack([cv2.resize(s, (256, int(256 * s.shape[0] / s.shape[1]))) for s in shots])
        cv2.imwrite(str(out.with_suffix(".jpg")), cv2.cvtColor(strip, cv2.COLOR_RGB2BGR))
        report["ok"] = len(shots) == len(drivers) and all(faces) and changed > 0.5
        if not report["ok"]:
            report["error"] = "twin frames missing, not a face, or not animated"
    except Exception as e:
        report["error"] = f"{e.__class__.__name__}: {e}"
        report["trace"] = traceback.format_exc()
        try:
            from . import pro_pack
            report["server_log_last"] = pro_pack.server().last_log_line()
            pro_pack.server().stop()
        except Exception:
            pass
    out.write_text(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


def img_resized(img, like):
    return cv2.resize(img, (like.shape[1], like.shape[0])) if img.shape != like.shape else img
