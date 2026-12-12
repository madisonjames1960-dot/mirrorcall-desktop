"""Face Swap only: what is shown while Face Swap (re)connects - never your real face."""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from .base import EngineParams, TwinEngine


def hold_picture(last: Optional[np.ndarray], text: str) -> np.ndarray:
    if last is None:
        img = np.full((360, 640, 3), 24, np.uint8)
    else:
        img = (last.astype(np.float32) * 0.45).astype(np.uint8)    # the last swapped picture, dimmed
    h, w = img.shape[:2]
    s = w / 640
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8 * s, max(1, int(2 * s)))
    cv2.putText(img, text, ((w - tw) // 2, (h + th) // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * s,
                (235, 235, 235), max(1, int(2 * s)), cv2.LINE_AA)
    return img


class HoldEngine(TwinEngine):
    name = "hold"
    title = "Reconnecting Face Swap"
    description = "Shown while Face Swap connects."
    rank = -10
    real_scene = True
    wants_camera = False

    def __init__(self, last: Optional[np.ndarray] = None, text: str = "Reconnecting Face Swap..."):
        self.frame = hold_picture(last, text)

    def load_reference(self, rgb, landmarks) -> None:
        pass

    def set_neutral(self, driver_landmarks) -> None:
        pass

    def render(self, driver_landmarks, params: EngineParams) -> np.ndarray:
        return self.frame

    @property
    def ready(self) -> bool:
        return True

    @property
    def calibrated(self) -> bool:
        return True

    def close(self) -> None:
        pass
