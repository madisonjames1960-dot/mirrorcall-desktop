"""Full body engine: your recorded body video + your live face on top.

It wraps any face engine (Standard, Pro or Cloud Face). The face engine animates the face of a
still picture taken from your sitting video; that face is then placed onto whichever body video
frame is playing (lined up with that frame's own face, soft edges). Your webcam also watches your
body: raise a hand and the raise-hand video plays, wave and the wave video plays.
"""
from __future__ import annotations

from typing import Dict, Optional

import cv2
import numpy as np

from .. import tracking as T
from ..body.clips import BodyClip
from ..body.player import BodyPlayer
from ..body.pose import GestureDetector, PoseTracker
from ..geometry import similarity
from .base import EngineParams, TwinEngine

POSE_EVERY = 2            # body tracking on every 2nd camera frame is plenty for gestures


class FullBodyEngine(TwinEngine):
    wants_camera = True

    def __init__(self, inner: TwinEngine, clips: Dict[str, BodyClip], pose_tracker=None, clock=None):
        self.inner = inner
        self.clips = clips
        self.player = BodyPlayer(clips, clock) if clock else BodyPlayer(clips)
        self.detector = GestureDetector()
        self._pose = pose_tracker
        self._n = 0
        self.gesture = "idle"
        idle = clips["idle"]
        self._still_i = 0
        self._still = idle.frame(self._still_i)
        self._still_lm = idle.face_lm[self._still_i]
        self._last: Optional[np.ndarray] = None
        # face outline from the still, for the soft-edged paste mask
        self._oval = np.array(T.FACE_OVAL)

    # ----- engine identity: report the face engine underneath (upgrades/tests rely on it) -----
    @property
    def name(self) -> str:                       # type: ignore[override]
        return self.inner.name

    @property
    def title(self) -> str:                      # type: ignore[override]
        return f"{self.inner.title} + Full body"

    def __getattr__(self, item):                 # stats, video_lag_s, client... come from the face engine
        if item in ("inner",):
            raise AttributeError(item)
        return getattr(self.inner, item)

    # ----- setup -----
    def load_reference(self, rgb: np.ndarray, landmarks: np.ndarray) -> None:
        # the face comes from the sitting video (same light and clothes as the body), not the photo
        self.inner.load_reference(self._still, self._still_lm)

    def set_neutral(self, driver_landmarks: np.ndarray) -> None:
        self.inner.set_neutral(driver_landmarks)

    @property
    def ready(self) -> bool:
        return self.inner.ready

    @property
    def calibrated(self) -> bool:
        return self.inner.calibrated

    # ----- per frame -----
    def feed_camera(self, rgb: np.ndarray, landmarks: Optional[np.ndarray]) -> None:
        self._n += 1
        if self._n % POSE_EVERY == 0:
            if self._pose is None:
                self._pose = PoseTracker()
            self.gesture = self.detector.update(self._pose.process(rgb)).name
        if getattr(self.inner, "wants_camera", False):
            self.inner.feed_camera(rgb, landmarks)

    def _face_points(self, face_img: np.ndarray) -> np.ndarray:
        """Face points of the face engine's picture (in that picture's pixels)."""
        pts = getattr(self.inner, "_out_pts", None)
        sx = face_img.shape[1] / self._still.shape[1]
        sy = face_img.shape[0] / self._still.shape[0]
        if pts is not None and len(pts) == len(T.MESH_POINTS):
            full = self._still_lm[:, :2] * [sx, sy]
            full = full.copy()
            full[T.MESH_POINTS] = pts                 # Standard: the moved face points
            return full.astype(np.float32)
        return (self._still_lm[:, :2] * [sx, sy]).astype(np.float32)

    def render(self, driver_landmarks: Optional[np.ndarray], params: EngineParams) -> np.ndarray:
        face_img = self.inner.render(driver_landmarks, params)
        kind, i, fade = self.player.step(self.gesture)
        clip = self.clips[kind]
        body = clip.frame(i)
        out = self._paste(face_img, body, clip.face_lm[i])
        if fade is not None:
            old_kind, old_i, w = fade
            old_clip = self.clips[old_kind]
            old = self._paste(face_img, old_clip.frame(old_i), old_clip.face_lm[old_i])
            if old.shape == out.shape:
                out = cv2.addWeighted(old, w, out, 1.0 - w, 0)
        self._last = out
        return out

    def _paste(self, face_img: np.ndarray, body: np.ndarray, body_lm: np.ndarray) -> np.ndarray:
        fp = self._face_points(face_img)
        rigid = T.RIGID_POINTS
        # where the face sits in the still vs. in this body frame (follows the body video's head)
        m, _, _ = similarity(self._still_lm[rigid, :2] * [face_img.shape[1] / self._still.shape[1],
                                                           face_img.shape[0] / self._still.shape[0]],
                             body_lm[rigid, :2])
        h, w = body.shape[:2]
        oval = fp[self._oval]
        c = oval.mean(0)
        oval = c + (oval - c) * 1.06
        mask = np.zeros(face_img.shape[:2], np.float32)
        cv2.fillPoly(mask, [np.round(oval).astype(np.int32)], 1.0)
        size = float(np.linalg.norm(fp[10] - fp[152]))
        k = max(3, int(size * 0.08) | 1)
        mask = cv2.GaussianBlur(cv2.erode(mask, np.ones((k // 2 + 1,) * 2, np.uint8)), (k * 2 + 1,) * 2, 0)
        # only work on the face area (fast)
        bx = cv2.transform((oval[None].astype(np.float32)), m).reshape(-1, 2)
        x0, y0 = np.maximum(np.floor(bx.min(0)) - k * 2, 0).astype(int)
        x1, y1 = np.minimum(np.ceil(bx.max(0)) + k * 2, [w, h]).astype(int)
        if x1 - x0 < 4 or y1 - y0 < 4:
            return body
        mm = m.copy()
        mm[:, 2] -= (x0, y0)
        size_roi = (int(x1 - x0), int(y1 - y0))
        face_roi = cv2.warpAffine(face_img, mm, size_roi, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        mask_roi = cv2.warpAffine(mask, mm, size_roi, flags=cv2.INTER_LINEAR)[..., None]
        out = body.copy()
        roi = out[y0:y1, x0:x1].astype(np.float32)
        out[y0:y1, x0:x1] = (roi * (1 - mask_roi) + face_roi.astype(np.float32) * mask_roi).astype(np.uint8)
        return out

    @property
    def body_state(self) -> str:
        return self.player.state_text

    def close(self) -> None:
        if hasattr(self.inner, "close"):
            self.inner.close()
        if self._pose is not None:
            self._pose.close()
            self._pose = None
