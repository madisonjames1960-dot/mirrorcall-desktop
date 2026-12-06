"""Phase A test: Standard engine vs LivePortrait on YOUR photo and YOUR clips, on a GPU server.

    python -m cloudface.phase_a --photo me.jpg --clips talk.mp4 turn.mp4 nod.mp4 --out results/

For every clip it writes a side-by-side video:
    your clip | Standard (laptop CPU) | LivePortrait | LivePortrait + smoothing
and a report (report.json + report.txt) with real speed numbers for this GPU.

Nothing here is used by the app or the live Cloud Face service; it only measures.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mirrorcall import cloud, tracking  # noqa: E402
from mirrorcall.engines import EngineParams  # noqa: E402
from mirrorcall.engines.lite_warp import LiteWarpEngine  # noqa: E402
from mirrorcall.filters import OneEuroFilter, smoothing_to_params  # noqa: E402

TILE_H = 480
CALIB_FRAMES = 10


def read_rgb(path: str) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise SystemExit(f"Can't read photo: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_clip(path: str, max_frames: int, width: int = 640):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"Can't open clip: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = []
    while len(frames) < max_frames:
        ok, bgr = cap.read()
        if not ok:
            break
        h, w = bgr.shape[:2]
        if w != width:
            bgr = cv2.resize(bgr, (width, int(round(h * width / w))), interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames, float(fps)


def synthetic_clip(img: np.ndarray, n: int):
    """Used only when no clip is given: the sample head tilting/nodding."""
    from mirrorcall.benchmark import driver_frames
    return list(driver_frames(img, n)), 20.0


def tile(rgb: np.ndarray, label: str) -> np.ndarray:
    h, w = rgb.shape[:2]
    t = cv2.resize(rgb, (int(round(w * TILE_H / h)), TILE_H), interpolation=cv2.INTER_AREA)
    t = cv2.cvtColor(t, cv2.COLOR_RGB2BGR)
    cv2.rectangle(t, (0, 0), (t.shape[1], 30), (20, 20, 20), -1)
    cv2.putText(t, label, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return t


def stats(ms: List[float]) -> Dict[str, float]:
    if not ms:
        return {}
    a = np.asarray(ms[3:] if len(ms) > 6 else ms)          # skip warm-up frames
    return {"mean_ms": round(float(a.mean()), 1), "p95_ms": round(float(np.percentile(a, 95)), 1),
            "fps_possible": round(1000.0 / max(float(a.mean()), 1e-3), 1)}


def steadiness(frames: List[np.ndarray]) -> Optional[float]:
    """Average change between frames (lower = steadier for the same motion)."""
    if len(frames) < 3:
        return None
    small = [cv2.resize(f, (128, 128)).astype(np.float32) for f in frames]
    return round(float(np.mean([np.abs(a - b).mean() for a, b in zip(small, small[1:])])), 2)


def make_renderer(kind: str, smooth: bool, random_weights: bool, lp_dir: Optional[str]):
    from cloudface.renderers import LivePortraitRenderer, StubRenderer
    if kind == "stub":
        return StubRenderer()
    return LivePortraitRenderer(lp_dir, load_weights=not random_weights, smooth=smooth)


def gpu_info() -> dict:
    try:
        import torch
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            return {"gpu": p.name, "vram_gb": round(p.total_memory / 2**30, 1),
                    "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
        return {"gpu": "none (CPU)"}
    except Exception as e:                                  # torch missing: stub runs
        return {"gpu": f"unknown ({e.__class__.__name__})"}


def run(photo: str, clips: List[str], out: str, renderer: str = "liveportrait", out_size: int = 512,
        max_frames: int = 300, random_weights: bool = False, lp_dir: Optional[str] = None) -> dict:
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ref = read_rgb(photo)
    ref_lm = tracking.detect_once(ref)
    if ref_lm is None:
        raise SystemExit("No face found in the photo. Use a clear, front-facing photo.")

    # LivePortrait set-up: photo framed exactly like the app does it (MediaPipe crop, no InsightFace)
    h, w = ref.shape[:2]
    s = min(1.0, cloud_ref_max() / max(h, w))
    ref_lp = cv2.resize(ref, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else ref
    lm_lp = ref_lm.copy()
    lm_lp[:, :2] *= s
    m_src = cloud.crop_matrix(lm_lp, cloud.SOURCE_SIZE, **cloud.SOURCE_CROP)
    source = cloud.crop(ref_lp, m_src, cloud.SOURCE_SIZE)
    paste = cloud.PasteBack(ref_lp, m_src, out_size)
    t = time.perf_counter()
    r_raw = make_renderer(renderer, False, random_weights, lp_dir)
    r_smooth = make_renderer(renderer, True, random_weights, lp_dir)
    load_s = time.perf_counter() - t
    t = time.perf_counter()
    r_raw.prepare(source)
    r_smooth.prepare(source)
    prepare_ms = (time.perf_counter() - t) * 1000 / 2

    report = {"when": time.strftime("%Y-%m-%d %H:%M:%S"), "host": platform.node(), "renderer": renderer,
              "random_weights": random_weights, "out_size": out_size, "model_load_s": round(load_s, 1),
              "photo_prepare_ms": round(prepare_ms, 1), "clips": []}
    if not clips:
        clips = [""]
    for clip in clips:
        frames, fps = read_clip(clip, max_frames) if clip else synthetic_clip(ref, min(max_frames, 60))
        name = Path(clip).stem if clip else "synthetic"
        tracker = tracking.FaceTracker()
        filt = OneEuroFilter(*smoothing_to_params(0.5))
        std = LiteWarpEngine("high")
        std.load_reference(ref, ref_lm)
        calib, writer = [], None
        t_track, t_std, t_raw, t_smooth, t_paste = [], [], [], [], []
        outs = {"std": [], "raw": [], "smooth": []}
        no_face = 0
        last = {"std": std._ref, "raw": paste.ref.astype(np.uint8), "smooth": paste.ref.astype(np.uint8)}
        for i, rgb in enumerate(frames):
            now = i / fps
            a = time.perf_counter()
            lm = tracker.process(rgb)
            t_track.append((time.perf_counter() - a) * 1000)
            if lm is None:
                no_face += 1
            else:
                lm = filt(lm, now)
                if not std.calibrated:
                    calib.append(lm)
                    if len(calib) >= CALIB_FRAMES:
                        std.set_neutral(np.mean(calib, axis=0))
                a = time.perf_counter()
                last["std"] = std.render(lm, EngineParams())
                t_std.append((time.perf_counter() - a) * 1000)
                drv = cloud.crop(rgb, cloud.crop_matrix(lm, cloud.DRIVER_SIZE, **cloud.DRIVER_CROP),
                                 cloud.DRIVER_SIZE)
                first = len(t_raw) == 0
                for key, r, times in (("raw", r_raw, t_raw), ("smooth", r_smooth, t_smooth)):
                    a = time.perf_counter()
                    face = r.render(drv, reset=first)
                    times.append((time.perf_counter() - a) * 1000)
                    if face.shape[0] != out_size:
                        face = cv2.resize(face, (out_size, out_size), interpolation=cv2.INTER_AREA)
                    a = time.perf_counter()
                    last[key] = paste.apply(face)
                    t_paste.append((time.perf_counter() - a) * 1000)
            for k in outs:
                outs[k].append(last[k])
            row = np.hstack([tile(rgb, "Your clip"), tile(last["std"], "Standard (CPU)"),
                             tile(last["raw"], "LivePortrait"), tile(last["smooth"], "LivePortrait + smoothing")])
            if writer is None:
                writer = cv2.VideoWriter(str(out_dir / f"{name}_compare.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps, (row.shape[1], row.shape[0]))
            writer.write(row)
            if i == len(frames) // 2:
                cv2.imwrite(str(out_dir / f"{name}_middle_frame.jpg"), row)
        if writer is not None:
            writer.release()
        tracker.close()
        report["clips"].append({
            "clip": clip or "synthetic", "frames": len(frames), "fps": round(fps, 1), "no_face_frames": no_face,
            "tracking": stats(t_track), "standard_cpu": stats(t_std), "liveportrait": stats(t_raw),
            "liveportrait_smoothed": stats(t_smooth), "paste_back": stats(t_paste),
            "liveportrait_steps_last_frame": {k: round(v, 1) for k, v in getattr(r_raw, "timings", {}).items()},
            "steadiness": {k: steadiness(v) for k, v in outs.items()},
            "video": f"{name}_compare.mp4",
        })
    report.update(gpu_info())
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    (out_dir / "report.txt").write_text(summary(report))
    return report


def cloud_ref_max() -> int:
    from mirrorcall.engines.cloud_face import MAX_REF
    return MAX_REF


def summary(r: dict) -> str:
    lines = [f"MirrorCall Phase A - {r['when']}",
             f"GPU: {r.get('gpu')}  VRAM: {r.get('vram_gb', '-')} GB  peak used: {r.get('peak_vram_gb', '-')} GB",
             f"Renderer: {r['renderer']}{' (RANDOM WEIGHTS - code test only)' if r['random_weights'] else ''}"
             f"  output {r['out_size']}px", ""]
    for c in r["clips"]:
        lp = c["liveportrait"].get("mean_ms", 0) + c["tracking"].get("mean_ms", 0) + c["paste_back"].get("mean_ms", 0)
        lines += [f"Clip: {c['clip']}  ({c['frames']} frames, no face in {c['no_face_frames']})",
                  f"  Face tracking        {c['tracking'].get('mean_ms')} ms",
                  f"  Standard (CPU)       {c['standard_cpu'].get('mean_ms')} ms",
                  f"  LivePortrait         {c['liveportrait'].get('mean_ms')} ms  (p95 {c['liveportrait'].get('p95_ms')})",
                  f"  Paste back           {c['paste_back'].get('mean_ms')} ms",
                  f"  => LivePortrait end to end about {lp:.0f} ms = {1000 / max(lp, 1):.0f} FPS possible "
                  f"(calls need 20-25)",
                  f"  Steadiness (lower = steadier): {c['steadiness']}",
                  f"  Video: {c['video']}", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photo", required=True)
    ap.add_argument("--clips", nargs="*", default=None, help="video files (default: every video in the photo's folder)")
    ap.add_argument("--out", default="phase_a_results")
    ap.add_argument("--renderer", default="liveportrait", choices=["liveportrait", "stub"])
    ap.add_argument("--out-size", type=int, default=512, choices=[384, 448, 512])
    ap.add_argument("--max-frames", type=int, default=300)
    ap.add_argument("--random-weights", action="store_true", help="code test without model files (ugly output)")
    ap.add_argument("--liveportrait-dir", default=os.environ.get("LIVEPORTRAIT_DIR"))
    a = ap.parse_args(argv)
    clips = a.clips
    if clips is None:
        folder = Path(a.photo).parent
        clips = sorted(p for ext in ("mp4", "mov", "MOV", "avi", "webm", "mkv")
                       for p in glob.glob(str(folder / f"*.{ext}")))
    r = run(a.photo, clips, a.out, a.renderer, a.out_size, a.max_frames, a.random_weights, a.liveportrait_dir)
    print(summary(r))
    print(f"Results in: {Path(a.out).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
