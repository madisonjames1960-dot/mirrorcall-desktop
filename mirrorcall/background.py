"""What is behind you in calls: your real room, your room blurred, your own picture, or a Virtual World.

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


BLUR_PX = 16                # blur of your room ("Blur my room"), at 1280 pixels wide, like the website
MODES = ("room", "blur", "picture", "world")


class Backdrop:
    """Puts what you chose behind the person: your room blurred, your own picture, or a Virtual World
    (framed so you sit in it naturally, see worlds.py). Create and use it in one thread (the video loop);
    set_image() / set_mode() may be called from any thread."""

    def __init__(self, segmenter_factory=None, clock=None):
        import time
        self._factory = segmenter_factory or _mediapipe_segmenter
        self._clock = clock or time.monotonic
        self._seg = None
        self._mode = "room"
        self._image: Optional[np.ndarray] = None
        self._world_fit = None
        self._fit: Optional[np.ndarray] = None
        self._fit_key = None
        self._mask: Optional[np.ndarray] = None
        self._place = None
        self._place_at = 0.0
        self._settle = 0
        self.error: Optional[str] = None

    @property
    def has_image(self) -> bool:
        """True when something is put behind the person (any mode but your real room)."""
        return self._mode != "room"

    @property
    def mode(self) -> str:
        return self._mode

    def set_image(self, rgb: Optional[np.ndarray]) -> None:
        """Your own picture (None = your real room). Kept for older callers; see set_mode."""
        self.set_mode("picture" if rgb is not None else "room", rgb)

    def set_mode(self, mode: str, image: Optional[np.ndarray] = None, fit=None) -> None:
        if mode not in MODES or (mode in ("picture", "world") and image is None):
            mode, image = "room", None
        self._mode = mode
        self._image = image if mode in ("picture", "world") else None
        self._world_fit = fit if mode == "world" else None
        if mode == "world" and fit is None:
            from .worlds import DEFAULT_FIT
            self._world_fit = DEFAULT_FIT
        self._fit_key = None
        self._mask = None
        self._place = None
        self._settle = 0

    def _outline(self, frame: np.ndarray):
        """(alpha at full size, outline at the working size) or None when the outline can't be made."""
        if self._seg is None:
            try:
                self._seg = self._factory()
            except Exception as e:              # never break the call over the background
                self.error = f"Background could not start: {e}"
                log.warning(self.error)
                return None
        h, w = frame.shape[:2]
        # the outline is worked out on a half-size copy (fast), then laid over the full picture
        sw, sh = (w // 2, h // 2) if w > 800 else (w, h)
        small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA) if (sw, sh) != (w, h) else frame
        try:
            m = self._seg(small)
        except Exception as e:
            self.error = f"Background stopped: {e}"
            log.warning(self.error)
            return None
        m = cv2.resize(m.astype(np.float32), (sw, sh), interpolation=cv2.INTER_LINEAR)
        if self._mask is not None and self._mask.shape == m.shape:
            m = 0.6 * m + 0.4 * self._mask       # steady the edge (no flicker), still follows you
        self._mask = m
        # snap the soft outline to the real edges in the picture (hair, shoulders)
        g = cv2.ximgproc.guidedFilter(small, m, max(4, sw // 100), 1e-3)
        a = np.clip((g - 0.3) / 0.4, 0.0, 1.0).astype(np.float32)   # firm inside, soft only at the edge
        if (sw, sh) != (w, h):
            a = cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)
        return a, m

    def apply(self, frame: np.ndarray) -> np.ndarray:
        mode = self._mode
        img = self._image
        if mode == "room" or self.error is not None:
            return frame
        out = self._outline(frame)
        if out is None:
            return frame
        a, m = out
        h, w = frame.shape[:2]
        frame = np.ascontiguousarray(frame)
        if mode == "blur":
            sw, sh = max(2, w // 4), max(2, h // 4)
            small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA)
            small = cv2.GaussianBlur(small, (0, 0), max(1.5, BLUR_PX * w / 1280 / 4))
            back = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
            return cv2.blendLinear(frame, back, a, 1.0 - a)
        if img is None:
            return frame
        if mode == "picture":
            key = (id(img), w, h)
            if self._fit_key != key:
                self._fit = cover(img, w, h)
                self._fit_key = key
            return cv2.blendLinear(frame, self._fit, a, 1.0 - a)
        return self._world(frame, a, m, img, w, h)

    def _world(self, frame, a, m, img, w, h):
        """A Virtual World: the scene a little bigger than the frame (its zoom), shown at your eye line,
        with you placed in it. Moves slowly, so leaning or a quick move never makes anything jump."""
        from .worlds import Place, person_box, place_person, scene_window
        fit = self._world_fit
        key = (id(img), w, h, fit)
        if self._fit_key != key:
            ih, iw = img.shape[:2]
            s = max(w / iw, h / ih) * max(1.0, fit.zoom)
            big = cover(img, max(w, int(round(iw * s))), max(h, int(round(ih * s))))
            self._fit = cv2.GaussianBlur(big, (0, 0), max(1.0, 2.5 * w / 1280))   # soft, like a camera on you
            self._fit_key = key
            self._place = None
            self._settle = 0
        now = self._clock()
        dt = min(0.5, now - self._place_at) if self._place is not None else 0.0
        self._place_at = now
        if self._place is None:
            self._place = Place()
        pl = self._place
        box = person_box(m)
        if box is not None:
            t = place_person(box, fit)
            fast = self._settle < 12              # first pictures with a person: go straight there
            k = 1.0 if fast else 1 - np.exp(-dt / 1.6)
            edge = t.ox != box.cx or t.oy != box.bottom   # cut by a frame edge: follow that quickly
            kq = 1.0 if fast else 1 - np.exp(-dt / 0.35)
            pl.s += (t.s - pl.s) * k
            pl.dx += (t.dx - pl.dx) * (kq if t.dx == 0 and edge else k)
            pl.eye += (t.eye - pl.eye) * k
            pl.ox += (t.ox - pl.ox) * kq
            pl.oy += (t.oy - pl.oy) * kq
            self._settle += 1
        sc = self._fit
        sx, sy = scene_window(sc.shape[1], sc.shape[0], w, h, fit, pl.eye)
        if pl.sy is None or self._settle < 12:
            pl.sy = sy
        else:
            pl.sy += (sy - pl.sy) * (1 - np.exp(-dt / 3))
        x0 = int(round(min(max(0, sx), sc.shape[1] - w)))
        y0 = int(round(min(max(0, pl.sy), sc.shape[0] - h)))
        back = sc[y0:y0 + h, x0:x0 + w]
        if back.shape[:2] != (h, w):
            back = cover(sc, w, h)
        # you: made smaller around the point that stays put, then moved sideways to your spot
        if abs(pl.s - 1) > 1e-3 or abs(pl.dx) > 1e-3:
            px, py = pl.ox * w, pl.oy * h
            M = np.float32([[pl.s, 0, px - pl.s * px + pl.dx * w], [0, pl.s, py - pl.s * py]])
            frame = cv2.warpAffine(frame, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            a = cv2.warpAffine(a, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return cv2.blendLinear(np.ascontiguousarray(frame), np.ascontiguousarray(back), a, 1.0 - a)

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
