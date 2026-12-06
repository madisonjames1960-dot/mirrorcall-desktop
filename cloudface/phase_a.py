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


def _box(lm: np.ndarray, shape, grow: float = 1.6):
    x0, y0 = lm[:, :2].min(0)
    x1, y1 = lm[:, :2].max(0)
    c, half = ((x0 + x1) / 2, (y0 + y1) / 2), max(x1 - x0, y1 - y0) * grow / 2
    h, w = shape[:2]
    return (int(max(0, c[0] - half)), int(max(0, c[1] - half)), int(min(w, c[0] + half)), int(min(h, c[1] + half)))


def zoom_sheet(path: Path, frames, outs: dict, ref_lm, ref_shape, lm_lp) -> None:
    """Face close-ups at 5 moments of the clip: rows = moments, columns = clip | Standard | LP | LP+smooth."""
    n = len(frames)
    if n == 0:
        return
    picks = sorted({min(n - 1, int(n * f)) for f in (0.1, 0.3, 0.5, 0.7, 0.95)})
    rows = []
    tracker = tracking.FaceTracker(static_image=True)
    for i in picks:
        cells = []
        dl = tracker.process(frames[i])
        src_box = _box(dl, frames[i].shape) if dl is not None else (0, 0, frames[i].shape[1], frames[i].shape[0])
        x0, y0, x1, y1 = src_box
        cells.append(cv2.resize(frames[i][y0:y1, x0:x1], (240, 240)))
        for key, lm in (("std", ref_lm), ("raw", lm_lp), ("smooth", lm_lp)):
            img = outs[key][i]
            x0, y0, x1, y1 = _box(lm, img.shape, 1.5)
            cells.append(cv2.resize(img[y0:y1, x0:x1], (240, 240)))
        rows.append(np.hstack(cells))
    tracker.close()
    sheet = np.vstack(rows)
    head = np.zeros((28, sheet.shape[1], 3), np.uint8)
    for j, t in enumerate(("Your clip", "Standard", "LivePortrait", "LP + smoothing")):
        cv2.putText(head, t, (8 + 240 * j, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), cv2.cvtColor(np.vstack([head, sheet]), cv2.COLOR_RGB2BGR))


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


def card_memory_gb() -> Optional[float]:
    """Memory in use on the whole graphics card (model + CUDA + everything), not just PyTorch's share."""
    try:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            return (total - free) / 2**30
    except Exception:
        pass
    return None


def live_run(frames: List[np.ndarray], fps: float, step) -> dict:
    """Play the clip in REAL time, like a webcam in a call: a new frame arrives every 1/fps seconds.

    When processing is slower than the camera, the frames that arrived meanwhile are skipped
    (dropped), exactly like the app does. Measures what a viewer would really get.
    """
    step(frames[0], 0.0)              # warm-up (first call loads models/graphs): not counted
    card_memory_gb()                  # first call imports the GPU library: not counted either
    start = time.perf_counter()
    last, done, dropped = -1, 0, 0
    delays, mem = [], []
    while True:
        now = time.perf_counter() - start
        idx = int(now * fps)
        if idx >= len(frames):
            break
        if idx <= last:                                    # waiting for the next camera frame
            time.sleep(max(0.0, (last + 1) / fps - now))
            continue
        dropped += idx - last - 1
        last = idx
        step(frames[idx], idx / fps)
        finished = time.perf_counter() - start
        delays.append((finished - idx / fps) * 1000)       # camera frame arrived -> picture ready
        m = card_memory_gb()
        if m is not None:
            mem.append(m)
        done += 1
    dropped += len(frames) - 1 - last                      # frames that arrived while the last one was made
    duration = max(time.perf_counter() - start, 1e-3)
    d = np.asarray(delays[3:] if len(delays) > 6 else delays or [0.0])
    return {"camera_fps": round(fps, 1), "delivered_fps": round(done / duration, 1),
            "frames_shown": done, "frames_dropped": dropped,
            "dropped_percent": round(100.0 * dropped / max(1, done + dropped), 1),
            "delay_ms_typical": round(float(np.median(d)), 1),
            "delay_ms_slow_5pct": round(float(np.percentile(d, 95)), 1),
            "gpu_card_memory_gb_peak": round(max(mem), 2) if mem else None}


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
                    face = r.render(drv, reset=first, t=now)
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
        zoom_sheet(out_dir / f"{name}_faces.jpg", frames, outs, ref_lm, ref.shape, lm_lp)
        tracker.close()
        # ---- live (real-time) runs: what a call would really get ----
        live = {}
        tr, fl = tracking.FaceTracker(), OneEuroFilter(*smoothing_to_params(0.5))
        std_live = LiteWarpEngine("high")
        std_live.load_reference(ref, ref_lm)
        cal = []

        def std_step(rgb, now):
            lm = tr.process(rgb)
            if lm is None:
                return
            lm = fl(lm, now)
            if not std_live.calibrated:
                cal.append(lm)
                if len(cal) >= CALIB_FRAMES:
                    std_live.set_neutral(np.mean(cal, axis=0))
            std_live.render(lm, EngineParams())
        live["standard_cpu"] = live_run(frames, fps, std_step)
        tr.close()
        tr, fl = tracking.FaceTracker(), OneEuroFilter(*smoothing_to_params(0.5))
        first = {"v": True}

        def lp_step(rgb, now):
            lm = tr.process(rgb)
            if lm is None:
                return
            lm = fl(lm, now)
            drv = cloud.crop(rgb, cloud.crop_matrix(lm, cloud.DRIVER_SIZE, **cloud.DRIVER_CROP), cloud.DRIVER_SIZE)
            face = r_smooth.render(drv, reset=first["v"])
            first["v"] = False
            if face.shape[0] != out_size:
                face = cv2.resize(face, (out_size, out_size), interpolation=cv2.INTER_AREA)
            paste.apply(face)
        live["liveportrait_smoothed"] = live_run(frames, fps, lp_step)
        tr.close()
        report["clips"].append({
            "live": live,
            "clip": clip or "synthetic", "frames": len(frames), "fps": round(fps, 1), "no_face_frames": no_face,
            "tracking": stats(t_track), "standard_cpu": stats(t_std), "liveportrait": stats(t_raw),
            "liveportrait_smoothed": stats(t_smooth), "paste_back": stats(t_paste),
            "liveportrait_steps_last_frame": {k: round(v, 1) for k, v in getattr(r_raw, "timings", {}).items()},
            "steadiness": {k: steadiness(v) for k, v in outs.items()},
            "video": f"{name}_compare.mp4",
        })
    report.update(gpu_info())
    lives = [lv.get("gpu_card_memory_gb_peak") for c in report["clips"] for lv in c.get("live", {}).values()]
    lives = [x for x in lives if x is not None]
    report["card_peak_gb"] = round(max(lives), 2) if lives else None
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    (out_dir / "report.txt").write_text(summary(report))
    return report


def cloud_ref_max() -> int:
    from mirrorcall.engines.cloud_face import MAX_REF
    return MAX_REF


QUALITY_CHECKLIST = [
    "Identity: does it still look exactly like the person in the photo?",
    "Mouth and jaw: natural lips, teeth and jaw when talking? (talk clip)",
    "Eyes: natural blinks and gaze? (blink clip)",
    "Head movement: turns and nods look right, no squeezing? (turn clip)",
    "Proportions: face width, nose and chin keep their shape?",
    "Skin texture: sharp and natural, not blurry or plastic? Skin tone kept?",
    "Lighting: colour and brightness match the photo, no flicker?",
    "Stability: no shimmer, jumps or wobble when holding still?",
    "Edges: no visible seam where the face meets hair, neck and background?",
]


def summary(r: dict) -> str:
    lines = [f"MirrorCall Phase A - {r['when']}",
             f"GPU: {r.get('gpu')}  ({r.get('vram_gb', '-')} GB on the card)",
             f"Renderer: {r['renderer']}{' (RANDOM WEIGHTS - code test only, ignore quality)' if r['random_weights'] else ''}"
             f"  output {r['out_size']}px", "",
             "=" * 70, "PART 1 - ANIMATION QUALITY (judge by eye in the videos)", "=" * 70,
             "Each video shows: your clip | Standard | LivePortrait | LivePortrait + smoothing.",
             "Score each engine 1-5 on:"]
    lines += [f"  [ ] {q}" for q in QUALITY_CHECKLIST]
    lines += ["", "Measured stability (average change between frames, lower = steadier for the same motion):"]
    for c in r["clips"]:
        st = c["steadiness"]
        lines.append(f"  {Path(c['clip']).name:20} Standard {st.get('std')}   LivePortrait {st.get('raw')}"
                     f"   + smoothing {st.get('smooth')}    video: {c['video']}")
    lines += ["", "=" * 70, "PART 2 - PROCESSING PERFORMANCE (measured on this machine)", "=" * 70,
              f"Model load {r['model_load_s']} s, photo preparation {r['photo_prepare_ms']} ms (once per call).",
              f"Peak GPU memory: PyTorch {r.get('peak_vram_gb', '-')} GB; whole card {r.get('card_peak_gb') or '-'} GB.", ""]
    for c in r["clips"]:
        lines += [f"Clip: {Path(c['clip']).name}  ({c['frames']} frames at {c['fps']} fps, no face in {c['no_face_frames']})",
                  "  Time per frame (each step on its own):",
                  f"    face tracking {c['tracking'].get('mean_ms')} ms | Standard {c['standard_cpu'].get('mean_ms')} ms"
                  f" | LivePortrait {c['liveportrait'].get('mean_ms')} ms (slowest 5%: {c['liveportrait'].get('p95_ms')})"
                  f" | paste back {c['paste_back'].get('mean_ms')} ms",
                  "  Live, in real time (like a call):"]
        for name, lv in c.get("live", {}).items():
            lines.append(f"    {name:24} {lv['delivered_fps']} fps shown of {lv['camera_fps']} | dropped "
                         f"{lv['frames_dropped']} ({lv['dropped_percent']}%) | delay {lv['delay_ms_typical']} ms "
                         f"(slow moments {lv['delay_ms_slow_5pct']} ms) | card memory {lv['gpu_card_memory_gb_peak'] or '-'} GB")
        lines.append("")
    lines += ["Notes:",
              "- 'delay' here is camera frame -> finished picture ON THIS SERVER. Network delay is extra:",
              "  measure it with the round-trip test from your laptop (cloudface.roundtrip).",
              "- Standard times here are this server's CPU. Your laptop's numbers come from benchmark.bat.",
              "- Calls look smooth at 20-25 fps shown with few drops; under 15 fps looks choppy."]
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
