"""Face tracking with Google MediaPipe Face Mesh (Apache 2.0, runs on CPU, models ship inside the pip package).

Returns 478 landmarks (468 face points + 10 iris points) in pixel coordinates.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import numpy as np

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# ---- landmark groups (MediaPipe Face Mesh indices) ----
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
             152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
LIPS = [0, 13, 14, 17, 37, 39, 40, 61, 78, 80, 81, 82, 84, 87, 88, 91, 95, 146, 178, 181, 185, 191,
        267, 269, 270, 291, 308, 310, 311, 312, 314, 317, 318, 321, 324, 375, 402, 405, 409, 415]
INNER_LIPS_RING = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
LEFT_EYE = [249, 263, 362, 373, 374, 380, 381, 382, 384, 385, 386, 387, 388, 390, 398, 466]
RIGHT_EYE = [7, 33, 133, 144, 145, 153, 154, 155, 157, 158, 159, 160, 161, 163, 173, 246]
LEFT_BROW = [276, 282, 283, 285, 293, 295, 296, 300, 334, 336]
RIGHT_BROW = [46, 52, 53, 55, 63, 65, 66, 70, 105, 107]
IRISES = [468, 469, 470, 471, 472, 473, 474, 475, 476, 477]
NOSE = [1, 2, 4, 5, 6, 19, 45, 48, 64, 94, 97, 98, 115, 168, 195, 197, 220, 275, 278, 294, 326, 327, 344, 440]
CHEEKS_FOREHEAD = [50, 280, 205, 425, 118, 347, 36, 266, 151, 9, 108, 337, 199, 175, 207, 427, 187, 411]

# points used to build the animation mesh (a subset keeps it fast on CPU)
MESH_POINTS = sorted(set(FACE_OVAL + LIPS + LEFT_EYE + RIGHT_EYE + LEFT_BROW + RIGHT_BROW
                         + IRISES + NOSE + CHEEKS_FOREHEAD))
# points that move with the head as a rigid block (used to separate head pose from expression).
# The chin (152) is left out on purpose: it moves when you talk, and made the whole face grow/tilt with speech.
RIGID_POINTS = [10, 234, 454, 1, 4, 6, 168, 197, 195, 33, 263, 133, 362, 127, 356, 9, 151]

# eye opening: (upper lid, lower lid, corner a, corner b)
_RIGHT_EYE_OPEN = (159, 145, 33, 133)
_LEFT_EYE_OPEN = (386, 374, 362, 263)


@dataclass
class FaceMetrics:
    eye_open: float      # ~0.25+ open, < 0.12 closed
    mouth_open: float    # 0 closed .. ~0.6 wide open
    smile: float         # mouth width / face width
    yaw: float           # rough left/right turn, -1..1


def metrics(lm: np.ndarray) -> FaceMetrics:
    def ratio(a, b, c, d):
        return float(np.linalg.norm(lm[a, :2] - lm[b, :2]) / (np.linalg.norm(lm[c, :2] - lm[d, :2]) + 1e-6))
    eye = (ratio(*_RIGHT_EYE_OPEN) + ratio(*_LEFT_EYE_OPEN)) / 2
    mouth = ratio(13, 14, 78, 308)
    face_w = np.linalg.norm(lm[234, :2] - lm[454, :2]) + 1e-6
    smile = float(np.linalg.norm(lm[61, :2] - lm[291, :2]) / face_w)
    nose_x = lm[1, 0]
    yaw = float(((nose_x - lm[234, 0]) / face_w - 0.5) * 2)
    return FaceMetrics(eye, mouth, smile, yaw)


class FaceTracker:
    """Wraps MediaPipe. One instance per video stream (it keeps tracking state)."""

    def __init__(self, static_image: bool = False):
        import mediapipe as mp
        self._mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=static_image,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def process(self, rgb: np.ndarray) -> Optional[np.ndarray]:
        """rgb: HxWx3 uint8. Returns (478, 3) float32 pixel coords, or None if no face."""
        h, w = rgb.shape[:2]
        res = self._mesh.process(rgb)
        if not res.multi_face_landmarks:
            return None
        pts = res.multi_face_landmarks[0].landmark
        arr = np.array([(p.x * w, p.y * h, p.z * w) for p in pts], dtype=np.float32)
        return arr

    def close(self) -> None:
        try:
            self._mesh.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def detect_once(rgb: np.ndarray) -> Optional[np.ndarray]:
    with FaceTracker(static_image=True) as t:
        return t.process(rgb)
