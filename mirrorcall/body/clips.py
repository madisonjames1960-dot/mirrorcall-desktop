"""Recorded body videos: checking them, keeping them small, and finding the useful moments.

Kinds:
  idle  - sitting naturally, relaxed (5-30 s). Required. Played back and forth as your body.
  hand  - raise one hand, hold it up a moment, lower it (2-10 s). Optional.
  wave  - raise a hand and wave, then lower it (2-10 s). Optional.

Frames are kept as JPEG in memory (a 15 s video is ~20 MB, not ~1 GB of raw pictures) and decoded
when shown. Each frame's face points are found once, here, so playback is cheap.
"""
from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

KINDS = {
    "idle": ("Sitting video", 5.0, 30.0),
    "hand": ("Raise-hand video", 2.0, 10.0),
    "wave": ("Wave video", 2.0, 10.0),
}
MAX_W, MAX_H = 1280, 720
TARGET_FPS = 20.0
JPEG_Q = 90


class ClipProblem(ValueError):
    """The video can't be used; the message says why in plain language."""


@dataclass
class BodyClip:
    kind: str
    fps: float
    jpegs: List[bytes]
    face_lm: np.ndarray                    # (n, 478, 3) face points per frame (gaps filled)
    size: Tuple[int, int]                  # (w, h)
    peak: int = 0                          # gesture clips: frame where the hand is highest
    extra: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.jpegs)

    @property
    def seconds(self) -> float:
        return len(self.jpegs) / self.fps

    def frame(self, i: int) -> np.ndarray:
        img = cv2.imdecode(np.frombuffer(self.jpegs[int(i)], np.uint8), cv2.IMREAD_COLOR)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # ----- storage (the caller encrypts these bytes) -----
    def to_bytes(self) -> bytes:
        buf = io.BytesIO()
        lens = np.array([len(j) for j in self.jpegs], np.int64)
        meta = json.dumps({"kind": self.kind, "fps": self.fps, "size": list(self.size), "peak": self.peak,
                           "extra": self.extra})
        np.savez(buf, meta=np.frombuffer(meta.encode(), np.uint8), lens=lens,
                 data=np.frombuffer(b"".join(self.jpegs), np.uint8), face=self.face_lm.astype(np.float16))
        return buf.getvalue()

    @classmethod
    def from_bytes(cls, b: bytes) -> "BodyClip":
        z = np.load(io.BytesIO(b), allow_pickle=False)
        meta = json.loads(z["meta"].tobytes().decode())
        data, lens = z["data"].tobytes(), z["lens"]
        starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
        jpegs = [data[s:s + n] for s, n in zip(starts, lens)]
        return cls(meta["kind"], float(meta["fps"]), jpegs, z["face"].astype(np.float32),
                   tuple(meta["size"]), int(meta.get("peak", 0)), meta.get("extra", {}))


def _fit(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    s = min(1.0, MAX_W / w, MAX_H / h)
    if s < 1.0:
        rgb = cv2.resize(rgb, (int(round(w * s)) // 2 * 2, int(round(h * s)) // 2 * 2), interpolation=cv2.INTER_AREA)
    return rgb


def read_video(path: str) -> Tuple[List[np.ndarray], float]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ClipProblem("This video file can't be opened. Use an .mp4 or .mov file.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = []
    while len(frames) < int(fps * 40):
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise ClipProblem("No pictures could be read from this video.")
    return frames, float(fps)


def prepare(kind: str, frames: List[np.ndarray], fps: float, progress=None) -> BodyClip:
    """Check a recorded video and turn it into a BodyClip. Raises ClipProblem with a clear reason."""
    from .. import tracking
    from .pose import L_WRIST, R_WRIST, PoseTracker
    if kind not in KINDS:
        raise ClipProblem(f"Unknown video type: {kind}")
    title, lo, hi = KINDS[kind]
    seconds = len(frames) / max(fps, 1e-6)
    if seconds < lo:
        raise ClipProblem(f"{title} is too short ({seconds:.0f} s). It needs at least {lo:.0f} seconds.")
    # keep about 20 pictures per second and at most `hi` seconds
    step = max(1, int(round(fps / TARGET_FPS)))
    picked = frames[: int(hi * fps)][::step]
    out_fps = fps / step
    tracker = tracking.FaceTracker()
    pose = PoseTracker() if kind != "idle" else None
    jpegs, lms, wrist_up = [], [], []
    try:
        for i, rgb in enumerate(picked):
            rgb = _fit(rgb)
            lms.append(tracker.process(rgb))
            if pose is not None:
                p = pose.process(rgb)
                if p is None:
                    wrist_up.append(-1.0)
                else:
                    wrist_up.append(float(max((1 - p[w, 1]) if p[w, 3] > 0.3 else -1.0 for w in (L_WRIST, R_WRIST))))
            ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])
            jpegs.append(jpg.tobytes())
            if progress:
                progress((i + 1) / len(picked))
    finally:
        tracker.close()
        if pose is not None:
            pose.close()
    found = [l is not None for l in lms]
    if sum(found) < 0.9 * len(found):
        raise ClipProblem(f"{title}: your face was not visible in {100 - 100 * sum(found) // len(found)}% of the video. "
                          "Keep your whole face in the picture, facing the camera, with good light.")
    # fill short gaps with the nearest frame that has a face
    idx = [i for i, f in enumerate(found) if f]
    filled = [lms[i] if found[i] else lms[min(idx, key=lambda k: abs(k - i))] for i in range(len(lms))]
    face = np.stack(filled).astype(np.float32)
    # the face should stay roughly where it is (your live head drives the face)
    noses = face[:, 1, :2]
    spread = float(np.linalg.norm(noses - noses.mean(0), axis=1).max())
    face_h = float(np.linalg.norm(face[:, 10, :2] - face[:, 152, :2], axis=1).mean())
    if face_h < 60:
        raise ClipProblem(f"{title}: your face is too small in the picture. Sit closer (face about a quarter "
                          "of the picture height).")
    extra = {"head_moves": round(spread / max(face_h, 1), 2)}
    h, w = _fit(picked[0]).shape[:2]
    clip = BodyClip(kind, out_fps, jpegs, face, (w, h), 0, extra)
    if kind != "idle":
        up = np.asarray(wrist_up)
        if up.max() < 0:
            raise ClipProblem(f"{title}: no hand was seen. Keep your hands in the picture (sit back a little).")
        clip.peak = int(np.argmax(up))
        rest = float(np.median(up[up >= 0])) if (up >= 0).any() else 0.0
        if up.max() - min(up[0], up[-1]) < 0.12:
            raise ClipProblem(f"{title}: the hand doesn't go up clearly. Start with hands down, raise one hand "
                              "above your shoulder, hold it a moment, then lower it.")
        clip.extra["rest"] = rest
    return clip
