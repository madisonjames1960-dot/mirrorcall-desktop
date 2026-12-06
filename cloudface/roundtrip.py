"""Phase A: TRUE round-trip test from your laptop to the Cloud Face GPU server.

Sends real face frames from your clips to the server, exactly like a live call, and times how long
each finished face takes to come back (network up + GPU + network down). Run it on the laptop:

    roundtrip.bat                      (Windows: asks for the test access code)
    python -m cloudface.roundtrip --code MCF1... --folder phase_a_input

Writes roundtrip_report.txt next to your clips. Nothing is saved on the server by this test.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path
from typing import List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mirrorcall import cloud, tracking  # noqa: E402
from mirrorcall.filters import OneEuroFilter, smoothing_to_params  # noqa: E402

from cloudface.phase_a import read_clip, read_rgb  # noqa: E402

CONNECT_WAIT_S = 60          # a stopped/sleeping pod can take a while to answer


def test_clip(client: cloud.CloudClient, frames: List[np.ndarray], fps: float) -> dict:
    tracker, filt = tracking.FaceTracker(), OneEuroFilter(*smoothing_to_params(0.5))
    before_rx, before_rtts = client.received, len(client.rtts)
    sent = busy = no_face = 0
    start = time.perf_counter()
    for i, rgb in enumerate(frames):
        wait = start + i / fps - time.perf_counter()        # play at real camera speed
        if wait > 0:
            time.sleep(wait)
        lm = tracker.process(rgb)
        if lm is None:
            no_face += 1
            continue
        lm = filt(lm, i / fps)
        crop = cloud.crop(rgb, cloud.crop_matrix(lm, cloud.DRIVER_SIZE, **cloud.DRIVER_CROP), cloud.DRIVER_SIZE)
        if client.send_frame(crop):
            sent += 1
        else:
            busy += 1                                        # 2 frames already on the way: skipped, like the app
    play_s = time.perf_counter() - start
    time.sleep(2.0)                                          # let the last faces come back
    tracker.close()
    got = client.received - before_rx
    rtts = list(client.rtts)[before_rtts:]
    r = np.asarray(rtts[3:] if len(rtts) > 6 else rtts or [0.0])
    return {"camera_fps": round(fps, 1), "frames_in_clip": len(frames), "sent": sent,
            "skipped_network_busy": busy, "no_face": no_face, "faces_back": got,
            "lost_or_dropped_by_server": max(0, sent - got),
            "faces_per_second": round(got / max(play_s, 1e-3), 1),
            "round_trip_ms_typical": round(float(np.median(r)), 1),
            "round_trip_ms_slow_5pct": round(float(np.percentile(r, 95)), 1),
            "round_trip_ms_best": round(float(r.min()), 1)}


def run(code: str, folder: str, out_size: int = 384, max_frames: int = 450) -> dict:
    c = cloud.parse(code.strip()) if isinstance(code, str) else code
    root = Path(folder)
    photo = root / "me.jpg"
    clips = sorted(p for ext in ("mp4", "mov", "MOV", "avi", "webm", "mkv") for p in glob.glob(str(root / f"*.{ext}")))
    if not photo.exists() or not clips:
        raise SystemExit(f"Put me.jpg and your clips (mp4/mov) in {root.resolve()}")
    ref = read_rgb(str(photo))
    lm = tracking.detect_once(ref)
    if lm is None:
        raise SystemExit("No face found in me.jpg")
    source = cloud.crop(ref, cloud.crop_matrix(lm, cloud.SOURCE_SIZE, **cloud.SOURCE_CROP), cloud.SOURCE_SIZE)
    print(f"Connecting to {c.server} ...")
    t = time.perf_counter()
    client = cloud.CloudClient(c.server, c.token, out_size=out_size)
    if not client.ready.wait(CONNECT_WAIT_S) or client.dead:
        raise SystemExit(f"Could not connect: {client.error or 'no answer'}")
    connect_s = time.perf_counter() - t
    client.send_source(source)
    if not client.source_ok.wait(CONNECT_WAIT_S) or client.dead:
        raise SystemExit(f"Server could not use the photo: {client.error}")
    report = {"when": time.strftime("%Y-%m-%d %H:%M:%S"), "server": c.server, "gpu": client.info.get("gpu"),
              "renderer": client.info.get("renderer"), "out_size": out_size,
              "connect_s": round(connect_s, 1), "clips": {}}
    try:
        for clip in clips:
            frames, fps = read_clip(clip, max_frames)
            print(f"Testing {Path(clip).name} ({len(frames)} frames, real time)...")
            report["clips"][Path(clip).name] = test_clip(client, frames, fps)
            if client.dead:
                report["error"] = client.error
                break
    finally:
        client.close()
    (root / "roundtrip_report.json").write_text(json.dumps(report, indent=2))
    (root / "roundtrip_report.txt").write_text(summary(report))
    return report


def summary(r: dict) -> str:
    lines = [f"MirrorCall Cloud Face round trip - {r['when']}",
             f"Server: {r['server']}   GPU: {r.get('gpu')}   renderer: {r.get('renderer')}   face size {r['out_size']}px",
             f"Connected in {r['connect_s']} s", "",
             "PROCESSING PERFORMANCE - real video round trip (laptop -> GPU -> laptop):"]
    for name, c in r["clips"].items():
        lines += [f"  {name}: round trip {c['round_trip_ms_typical']} ms typical, {c['round_trip_ms_slow_5pct']} ms in slow "
                  f"moments (best {c['round_trip_ms_best']} ms)",
                  f"     faces back {c['faces_per_second']}/s of {c['camera_fps']} camera fps | sent {c['sent']}, "
                  f"came back {c['faces_back']}, skipped (network busy) {c['skipped_network_busy']}, "
                  f"lost {c['lost_or_dropped_by_server']}"]
    if r.get("error"):
        lines.append(f"  STOPPED EARLY: {r['error']}")
    lines += ["", "How to read it: under ~150 ms feels live (MirrorCall delays the voice to match).",
              "150-250 ms is usable. Over 250 ms, or under 15 faces/s, is not good enough for calls from here."]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", help="test access code (MCF1...)")
    ap.add_argument("--folder", default="phase_a_input", help="folder with me.jpg and your clips")
    ap.add_argument("--size", type=int, default=384, choices=[384, 448, 512], help="face size sent back")
    a = ap.parse_args(argv)
    code = a.code or input("Paste the test access code: ")
    r = run(code, a.folder, a.size)
    print(summary(r))
    print(f"Saved: {Path(a.folder).resolve() / 'roundtrip_report.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
