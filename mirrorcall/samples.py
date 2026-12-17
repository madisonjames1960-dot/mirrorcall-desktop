"""The bundled sample face (public-domain NASA portrait) and a synthetic head motion.

Used by the connection tests on the Upgrades page and the self-check, so results don't depend on
lighting or a webcam.
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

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
