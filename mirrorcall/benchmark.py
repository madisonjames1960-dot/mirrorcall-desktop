"""Measure real speed on THIS computer:  python -m mirrorcall --benchmark

Uses the bundled sample face (public-domain NASA portrait) moved by a synthetic head motion,
so results don't depend on lighting or a webcam. Prints a table and saves benchmark.json.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from . import __version__, hardware, tracking
from .compositor import Compositor
from .engines import EngineParams
from .engines.lite_warp import QUALITY_SIZE, LiteWarpEngine
from .paths import data_dir

SAMPLE = Path(__file__).parent / "assets" / "sample_face.jpg"


def sample_face() -> np.ndarray:
    return cv2.cvtColor(cv2.imread(str(SAMPLE)), cv2.COLOR_BGR2RGB)


def driver_frames(img: np.ndarray, n: int = 60):
    """Head tilts and nods, like a person talking."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (640, int(640 * h / w)))
    for i in range(n):
        a = 8 * math.sin(i / 6)
        dx, dy = 10 * math.sin(i / 9), 6 * math.sin(i / 5)
        m = cv2.getRotationMatrix2D((small.shape[1] / 2, small.shape[0] / 2), a, 1.0)
        m[:, 2] += (dx, dy)
        yield cv2.warpAffine(small, m, (small.shape[1], small.shape[0]), borderMode=cv2.BORDER_REPLICATE)


def run(frames: int = 60) -> dict:
    hw = hardware.detect()
    img = sample_face()
    ref_lm = tracking.detect_once(img)
    if ref_lm is None:
        raise RuntimeError("Sample face not detected - MediaPipe install problem")
    drivers = list(driver_frames(img, frames))
    tracker = tracking.FaceTracker()
    t = time.perf_counter()
    lms = [tracker.process(f) for f in drivers]
    track_ms = (time.perf_counter() - t) / len(drivers) * 1000
    tracker.close()
    lms = [l for l in lms if l is not None]
    results = {}
    comp = Compositor((1280, 720))
    for q in QUALITY_SIZE:
        eng = LiteWarpEngine(q)
        eng.load_reference(img, ref_lm)
        eng.set_neutral(lms[0])
        p = EngineParams()
        eng.render(lms[0], p)  # warm-up
        t = time.perf_counter()
        for lm in lms:
            out = eng.render(lm, p)
            comp.compose(out)
        per = (time.perf_counter() - t) / len(lms) * 1000
        total = per + track_ms
        results[q] = {"render_ms": round(per, 1), "total_ms": round(total, 1),
                      "max_fps": round(1000 / total, 1)}
    report = {
        "version": __version__, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "cpu": hw.cpu, "threads": hw.threads, "ram_gb": hw.ram_gb, "gpu": hw.gpu_text,
        "tracking_ms": round(track_ms, 1), "lite_engine": results,
    }
    (data_dir() / "benchmark.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> int:
    print("MirrorCall benchmark - please wait about 30 seconds...")
    r = run()
    print(f"CPU: {r['cpu']} ({r['threads']} threads), RAM {r['ram_gb']} GB, GPU: {r['gpu']}")
    print(f"Face tracking: {r['tracking_ms']} ms per frame")
    print(f"{'Quality':8} {'Render ms':>10} {'Total ms':>9} {'Max FPS':>8}")
    for q, v in r["lite_engine"].items():
        print(f"{q:8} {v['render_ms']:>10} {v['total_ms']:>9} {v['max_fps']:>8}")
    print(f"Saved to {data_dir() / 'benchmark.json'}")
    return 0
