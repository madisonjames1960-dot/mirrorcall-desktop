"""Body tracking and gesture detection from the webcam.

Uses MediaPipe Pose with the model that ships INSIDE MirrorCall (model_complexity=1). The lighter
model would try to download from the internet at run time, so it is never used.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

# MediaPipe Pose landmark numbers
L_SHOULDER, R_SHOULDER, L_WRIST, R_WRIST, NOSE = 11, 12, 15, 16, 0
POSE_WIDTH = 320            # body tracking runs on a small copy of the camera picture (fast)


class PoseTracker:
    def __init__(self):
        import mediapipe as mp
        self._pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=1,
                                             enable_segmentation=False, smooth_landmarks=True,
                                             min_detection_confidence=0.5, min_tracking_confidence=0.5)

    def process(self, rgb: np.ndarray) -> Optional[np.ndarray]:
        """Returns (33, 4) array of x, y (0..1 of the picture), z, visibility - or None."""
        import cv2
        h, w = rgb.shape[:2]
        small = cv2.resize(rgb, (POSE_WIDTH, max(1, int(h * POSE_WIDTH / w)))) if w > POSE_WIDTH else rgb
        r = self._pose.process(small)
        if not r.pose_landmarks:
            return None
        return np.array([(p.x, p.y, p.z, p.visibility) for p in r.pose_landmarks.landmark], np.float32)

    def close(self) -> None:
        try:
            self._pose.close()
        except Exception:
            pass


@dataclass
class Gesture:
    hand_up: bool = False
    waving: bool = False
    side: str = ""          # "left" / "right" (the person's own hand)

    @property
    def name(self) -> str:
        return "wave" if self.waving else ("hand" if self.hand_up else "idle")


class GestureDetector:
    """Hand raised = a wrist clearly above its shoulder. Waving = raised hand moving side to side.

    Decisions need a few frames in a row (no flicker), and a hand counts only when the camera
    actually sees it (visibility).
    """
    ON_FRAMES, OFF_FRAMES = 3, 5
    MIN_VIS = 0.5

    def __init__(self):
        self.state = Gesture()
        self._on = self._off = 0
        self._xs: deque = deque(maxlen=15)

    def reset(self) -> None:
        self.__init__()

    def _raised(self, p: np.ndarray):
        sw = float(abs(p[L_SHOULDER, 0] - p[R_SHOULDER, 0])) or 0.2
        best = None
        for side, wr, sh in (("left", L_WRIST, L_SHOULDER), ("right", R_WRIST, R_SHOULDER)):
            if p[wr, 3] < self.MIN_VIS or p[sh, 3] < self.MIN_VIS:
                continue
            height = (p[sh, 1] - p[wr, 1]) / sw           # how far above the shoulder, in shoulder widths
            if height > 0.25 and (best is None or height > best[1]):
                best = (side, height, wr)
        return best

    def update(self, pose: Optional[np.ndarray]) -> Gesture:
        raised = self._raised(pose) if pose is not None else None
        if raised:
            self._on, self._off = self._on + 1, 0
            self._xs.append(float(pose[raised[2], 0]))
        else:
            self._on, self._off = 0, self._off + 1
        if not self.state.hand_up and self._on >= self.ON_FRAMES:
            self.state = Gesture(True, False, raised[0])
        elif self.state.hand_up and self._off >= self.OFF_FRAMES:
            self.state = Gesture()
            self._xs.clear()
        if self.state.hand_up:
            self.state.waving = self._is_waving()
        return self.state

    def _is_waving(self) -> bool:
        xs = np.asarray(self._xs)
        if len(xs) < 8:
            return False
        d = np.diff(xs)
        d = d[np.abs(d) > 0.004]                           # ignore tiny shakes
        turns = int(np.sum(np.sign(d[1:]) != np.sign(d[:-1]))) if len(d) > 1 else 0
        return turns >= 2 and float(xs.max() - xs.min()) > 0.05
