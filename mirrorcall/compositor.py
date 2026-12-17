"""Places the twin on the output canvas and draws the disclosure tag.

A small, faint tag is drawn on EVERY frame that leaves the app (virtual camera, calls).
Its wording (e.g. "Digital presenter") and its corner can be chosen, but it can't be turned off,
left blank, or made too small or faint to read.
"""
from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

DEFAULT_TAG = "Digital twin"
MAX_TAG_LEN = 32
CORNERS = {"top-right": "Top right", "top-left": "Top left",
           "bottom-right": "Bottom right", "bottom-left": "Bottom left"}
DEFAULT_CORNER = "top-right"
TAG_OPACITY = 0.6            # how strongly the tag shows over the picture (faint but still readable)


def clean_corner(corner) -> str:
    return corner if corner in CORNERS else DEFAULT_CORNER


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

    def compose(self, frame: np.ndarray, label: bool = True, tag: str = DEFAULT_TAG,
                corner: str = DEFAULT_CORNER) -> np.ndarray:
        w, h = self.size
        fh, fw = frame.shape[:2]
        s = min(w / fw, h / fh)
        nw, nh = int(round(fw * s)), int(round(fh * s))
        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR if s > 1 else cv2.INTER_AREA)
        canvas = self._background(frame).copy()
        x, y = (w - nw) // 2, (h - nh) // 2
        canvas[y:y + nh, x:x + nw] = resized
        if label:
            draw_disclosure(canvas, tag, corner)
        return canvas


def draw_disclosure(img: np.ndarray, text: str = DEFAULT_TAG, corner: str = DEFAULT_CORNER) -> None:
    """Small, faint tag in the chosen corner (like a TV channel logo)."""
    text = clean_tag(text)
    corner = clean_corner(corner)
    h, w = img.shape[:2]
    scale = max(0.3, w / 3600)                     # about 0.36 at 1280 wide (small, still readable)
    thick = 1
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    pad = max(4, int(th * 0.5))
    dot = th // 2
    bw, bh = tw + 3 * pad + 2 * dot, th + 2 * pad
    mx, my = int(w * 0.015), int(h * 0.022)        # gap from the edges
    x0 = w - mx - bw if corner.endswith("right") else mx
    y0 = h - my - bh if corner.startswith("bottom") else my
    x1, y1 = x0 + bw, y0 + bh
    roi = img[y0:y1, x0:x1].astype(np.float32)
    # light dark backing; a little darker over bright areas so the light text stays readable
    k = 0.3 + 0.4 * float(np.clip((roi.mean() - 110) / 110, 0, 1))
    tag = roi * (1 - k) + np.array((18, 18, 22), np.float32) * k
    layer = tag.astype(np.uint8)
    cy = bh // 2
    cv2.circle(layer, (pad + dot, cy), max(1, dot), (150, 220, 140), -1, cv2.LINE_AA)
    cv2.putText(layer, text, (2 * pad + 2 * dot, bh - pad), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (235, 235, 235), thick, cv2.LINE_AA)
    img[y0:y1, x0:x1] = (roi * (1 - TAG_OPACITY) + layer.astype(np.float32) * TAG_OPACITY).astype(np.uint8)
