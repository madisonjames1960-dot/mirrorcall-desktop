"""Your own background picture behind you in calls (Face Swap and Full Look).

fal.ai and Decart can only change the background from a written description, and they take one
picture per call (the face). So the background picture is put in here, on the laptop, for free:
1. MediaPipe's selfie model finds the person in each picture (no internet, no cost).
2. Everything that is not the person is replaced by the chosen picture.
The edge is snapped to the real edges in the picture and steadied over a few pictures, so hair
and shoulders stay clean and don't flicker.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .paths import data_dir

log = logging.getLogger(__name__)

FILE_NAME = "background.jpg"
MAX_SIDE = 1920             # stored picture size (calls are 720p at most)
MIN_SIDE = 320              # smaller pictures look blocky behind you


def background_file() -> Path:
    return data_dir() / FILE_NAME


def read_image(path) -> Optional[np.ndarray]:
    """RGB picture from a file, or None. Works with non-ASCII Windows paths."""
    try:
        data = np.fromfile(str(path), np.uint8)
    except OSError:
        return None
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if bgr is None:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def save_background(src_path) -> tuple[Optional[np.ndarray], str]:
    """Copies the chosen picture into MirrorCall's own folder. Returns (rgb, message);
    rgb is None when the picture can't be used, and the message says why."""
    rgb = read_image(src_path)
    if rgb is None:
        return None, "Could not open this image file."
    h, w = rgb.shape[:2]
    if min(h, w) < MIN_SIDE:
        return None, f"This picture is too small ({w}x{h}). Use one at least {MIN_SIDE} px on each side."
    if max(h, w) > MAX_SIDE:
        s = MAX_SIDE / max(h, w)
        rgb = cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        return None, "Could not save this picture."
    tmp = background_file().with_suffix(".tmp")
    tmp.write_bytes(buf.tobytes())
    tmp.replace(background_file())
    msg = "Background picture set."
    if abs(rgb.shape[1] / rgb.shape[0] - 16 / 9) > 0.25:
        msg += " It is not a wide (16:9) picture, so its edges will be cut to fit."
    return rgb, msg


def load_saved() -> Optional[np.ndarray]:
    f = background_file()
    return read_image(f) if f.exists() else None


def remove_saved() -> None:
    try:
        background_file().unlink()
    except FileNotFoundError:
        pass


def cover(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """Scale the picture to fill w x h and cut the extra edges (never stretched)."""
    ih, iw = img.shape[:2]
    s = max(w / iw, h / ih)
    nw, nh = max(w, int(round(iw * s))), max(h, int(round(ih * s)))
    big = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    x, y = (nw - w) // 2, (nh - h) // 2
    return np.ascontiguousarray(big[y:y + h, x:x + w])


class Backdrop:
    """Puts the chosen picture behind the person. Create and use it in one thread (the video loop);
    set_image() may be called from any thread."""

    def __init__(self, segmenter_factory=None):
        self._factory = segmenter_factory or _mediapipe_segmenter
        self._seg = None
        self._image: Optional[np.ndarray] = None
        self._fit: Optional[np.ndarray] = None
        self._fit_key = None
        self._mask: Optional[np.ndarray] = None
        self.error: Optional[str] = None

    @property
    def has_image(self) -> bool:
        return self._image is not None

    def set_image(self, rgb: Optional[np.ndarray]) -> None:
        self._image = rgb
        self._fit_key = None
        self._mask = None

    def apply(self, frame: np.ndarray) -> np.ndarray:
        img = self._image
        if img is None or self.error is not None:
            return frame
        if self._seg is None:
            try:
                self._seg = self._factory()
            except Exception as e:              # never break the call over the background
                self.error = f"Background picture could not start: {e}"
                log.warning(self.error)
                return frame
        h, w = frame.shape[:2]
        key = (id(img), w, h)
        if self._fit_key != key:
            self._fit = cover(img, w, h)
            self._fit_key = key
        # the outline is worked out on a half-size copy (fast), then laid over the full picture
        sw, sh = (w // 2, h // 2) if w > 800 else (w, h)
        small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA) if (sw, sh) != (w, h) else frame
        try:
            m = self._seg(small)
        except Exception as e:
            self.error = f"Background picture stopped: {e}"
            log.warning(self.error)
            return frame
        m = cv2.resize(m.astype(np.float32), (sw, sh), interpolation=cv2.INTER_LINEAR)
        if self._mask is not None and self._mask.shape == m.shape:
            m = 0.6 * m + 0.4 * self._mask       # steady the edge (no flicker), still follows you
        self._mask = m
        # snap the soft outline to the real edges in the picture (hair, shoulders)
        m = cv2.ximgproc.guidedFilter(small, m, max(4, sw // 100), 1e-3)
        a = np.clip((m - 0.3) / 0.4, 0.0, 1.0).astype(np.float32)   # firm inside, soft only at the edge
        if (sw, sh) != (w, h):
            a = cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)
        return cv2.blendLinear(np.ascontiguousarray(frame), self._fit, a, 1.0 - a)

    def close(self) -> None:
        seg, self._seg = self._seg, None
        if seg is not None and hasattr(seg, "close"):
            try:
                seg.close()
            except Exception:
                pass


class _MediaPipeSegmenter:
    def __init__(self):
        import mediapipe as mp
        # the 'landscape' model: made for video calls, fast, and kept chests and badges whole in tests
        self._s = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        res = self._s.process(np.ascontiguousarray(rgb))
        if res.segmentation_mask is None:
            raise RuntimeError("no person outline")
        return res.segmentation_mask

    def close(self) -> None:
        self._s.close()


def _mediapipe_segmenter():
    return _MediaPipeSegmenter()
