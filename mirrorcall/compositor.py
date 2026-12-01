"""Places the twin on the output canvas and draws the disclosure tag.

A small, discreet tag is drawn on EVERY frame that leaves the app (virtual camera, calls).
Its wording can be customised (e.g. "Digital presenter"), but it can't be turned off or left blank.
"""
from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

DEFAULT_TAG = "Digital twin"
MAX_TAG_LEN = 32


def clean_tag(text) -> str:
    """Custom wording for the tag. Empty or junk falls back to the default - never blank."""
    t = " ".join(str(text or "").split())[:MAX_TAG_LEN]
    t = "".join(ch for ch in t if 32 <= ord(ch) < 127)  # OpenCV font draws plain ASCII only
    return t.strip() if len(t.strip()) >= 3 else DEFAULT_TAG


class Compositor:
    def __init__(self, size: Tuple[int, int] = (1280, 720)):
        self.size = size
        self._bg: Optional[np.ndarray] = None
        self._bg_key = None

    def _background(self, frame: np.ndarray) -> np.ndarray:
        """Blurred, stretched copy of the photo behind it (computed once per reference)."""
        key = (frame.shape, self.size)
        if self._bg is None or self._bg_key != key:
            w, h = self.size
            small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
            bg = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
            bg = cv2.GaussianBlur(bg, (0, 0), 9)
            self._bg = (bg.astype(np.float32) * 0.55).astype(np.uint8)
            self._bg_key = key
        return self._bg

    def reset(self) -> None:
        self._bg = None

    def compose(self, frame: np.ndarray, label: bool = True, tag: str = DEFAULT_TAG) -> np.ndarray:
        w, h = self.size
        fh, fw = frame.shape[:2]
        s = min(w / fw, h / fh)
        nw, nh = int(round(fw * s)), int(round(fh * s))
        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR if s > 1 else cv2.INTER_AREA)
        canvas = self._background(frame).copy()
        x, y = (w - nw) // 2, (h - nh) // 2
        canvas[y:y + nh, x:x + nw] = resized
        if label:
            draw_disclosure(canvas, tag)
        return canvas


def draw_disclosure(img: np.ndarray, text: str = DEFAULT_TAG) -> None:
    """Small, semi-transparent tag in the top-right corner (like a TV channel logo)."""
    text = clean_tag(text)
    h, w = img.shape[:2]
    scale = max(0.32, w / 3000)
    thick = 1
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    pad = max(5, int(th * 0.6))
    dot = th // 2 + 1
    x1, y0 = w - int(w * 0.018), int(h * 0.025)
    x0 = x1 - (tw + 3 * pad + 2 * dot)
    y1 = y0 + th + 2 * pad
    roi = img[y0:y1, x0:x1].astype(np.float32)
    img[y0:y1, x0:x1] = (roi * 0.55 + np.array((18, 18, 22), np.float32) * 0.45).astype(np.uint8)
    cy = (y0 + y1) // 2
    cv2.circle(img, (x0 + pad + dot, cy), dot, (150, 220, 140), -1, cv2.LINE_AA)
    cv2.putText(img, text, (x0 + 2 * pad + 2 * dot, y1 - pad), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (235, 235, 235), thick, cv2.LINE_AA)
