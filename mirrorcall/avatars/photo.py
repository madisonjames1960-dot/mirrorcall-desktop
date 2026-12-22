"""Prepares the reference photo for each provider's documented size and format (kept in memory only)."""
from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

from .base import ProviderError


def _face_box(rgb: np.ndarray, landmarks) -> Optional[Tuple[float, float, float, float]]:
    if landmarks is None or len(landmarks) < 10:
        return None
    pts = np.asarray(landmarks)[:, :2]
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    return float(x0), float(y0), float(x1), float(y1)


def portrait(rgb: np.ndarray, landmarks, out_w: int, out_h: int, face_frac: float = 0.42) -> np.ndarray:
    """Crop to out_w:out_h around the face (head and shoulders, face a bit above centre), then resize."""
    h, w = rgb.shape[:2]
    aspect = out_w / out_h
    box = _face_box(rgb, landmarks)
    if box is None:
        cx, cy, ch = w / 2, h / 2, float(h)
    else:
        x0, y0, x1, y1 = box
        fh = max(1.0, y1 - y0)
        ch = fh / face_frac                         # face takes about this part of the picture height
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 + ch * 0.12
    ch = min(ch, h, w / aspect)
    cw = ch * aspect
    a = int(round(min(max(0.0, cx - cw / 2), w - cw)))
    b = int(round(min(max(0.0, cy - ch / 2), h - ch)))
    crop = rgb[b:b + int(round(ch)), a:a + int(round(cw))]
    if crop.size == 0:
        raise ProviderError("Could not crop the photo.")
    interp = cv2.INTER_AREA if crop.shape[0] > out_h else cv2.INTER_CUBIC
    return cv2.resize(crop, (out_w, out_h), interpolation=interp)


def fit_max(rgb: np.ndarray, max_side: int) -> np.ndarray:
    s = max_side / max(rgb.shape[:2])
    if s >= 1:
        return rgb
    return cv2.resize(rgb, (max(1, int(rgb.shape[1] * s)), max(1, int(rgb.shape[0] * s))),
                      interpolation=cv2.INTER_AREA)


def jpeg(rgb: np.ndarray, max_bytes: int, quality: int = 92) -> bytes:
    """JPEG under max_bytes (lowers quality, then size, if needed). No EXIF or other metadata."""
    img = rgb
    for _ in range(12):
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise ProviderError("Could not encode the photo.")
        if len(buf) <= max_bytes:
            return buf.tobytes()
        if quality > 70:
            quality -= 8
        else:
            img = cv2.resize(img, (int(img.shape[1] * 0.85), int(img.shape[0] * 0.85)), interpolation=cv2.INTER_AREA)
    raise ProviderError("The photo is too large for this provider.")


def is_jpeg(data: bytes) -> bool:
    return data[:3] == b"\xff\xd8\xff"


def decode(data: bytes) -> np.ndarray:
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        raise ProviderError("Could not read the photo.")
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)


def for_provider(provider_id: str, rgb: np.ndarray, landmarks=None) -> bytes:
    """The photo as each provider documents it."""
    if provider_id == "lemonslice":            # "The image should be 368x560 pixels", max 4 MB
        return jpeg(portrait(rgb, landmarks, 368, 560), 4 * 1024 * 1024)
    if provider_id == "anam":                  # JPEG/PNG/WebP, max 4.5 MB; Anam crops/outpaints itself
        return jpeg(fit_max(rgb, 1536), 4_400_000)
    if provider_id == "did":                   # JPEG/PNG; talk avatars show the face
        return jpeg(portrait(rgb, landmarks, 768, 1024, face_frac=0.36), 4 * 1024 * 1024)
    return jpeg(fit_max(rgb, 1280), 4 * 1024 * 1024)
