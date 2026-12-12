"""Face Swap TEST on this laptop: free, no cloud GPU - slow (a few updates per second), for seeing the look.

The swap runs in a background thread, so the app and the call stay responsive; the picture you
send updates as fast as this computer can swap. Your real face is never shown: until the first
swap is ready a "Preparing" card is shown, and if your face is lost the last swapped picture stays.

Personal use only (the swap model's licence is non-commercial).
"""
from __future__ import annotations

import threading
import time
from typing import Optional

import cv2
import numpy as np

from .. import faceswap
from .base import EngineParams, EngineUnavailable, TwinEngine

WORK_WIDTH = 640
MAX_PHOTO = 720


def _card(text: str, w: int = 640, h: int = 360) -> np.ndarray:
    img = np.full((h, w, 3), 24, np.uint8)
    cv2.putText(img, text, (int(w * 0.12), h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (220, 220, 220), 2, cv2.LINE_AA)
    return img


class LocalSwapEngine(TwinEngine):
    name = "local_swap"
    title = "Face Swap test (this laptop, slow)"
    description = "Free preview of Face Swap on this computer. Slow; for checking the look, not for calls."
    rank = -1                 # never picked automatically - only when you switch the test on
    wants_camera = True
    real_scene = True

    def __init__(self, quality: str = "medium", swapper_factory=None):
        self._factory = swapper_factory or faceswap.LocalSwapper
        self.sw = None
        self._last = _card("Preparing Face Swap test...")
        self._job = None
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.error: Optional[str] = None
        self._swaps = 0
        self._swap_ms = 0.0
        self._started = 0.0

    @classmethod
    def availability(cls) -> Optional[str]:
        try:
            import onnx  # noqa: F401
            import onnxruntime  # noqa: F401
        except Exception:
            return "The Face Swap test needs the onnxruntime and onnx packages (run install.bat again)."
        if not faceswap.models_ready():
            return "Download the Face Swap test files first (Upgrades page)."
        return None

    def load_reference(self, rgb: np.ndarray, landmarks: np.ndarray) -> None:
        h, w = rgb.shape[:2]
        s = min(1.0, MAX_PHOTO / max(h, w))
        lm = landmarks.astype(np.float32).copy()
        if s < 1:
            rgb = cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
            lm[:, :2] *= s
        try:
            self.sw = self._factory()
            if hasattr(self.sw, "set_quality"):
                self.sw.set_quality(**faceswap.user_options())
            self.sw.set_source(np.ascontiguousarray(rgb), lm)
        except FileNotFoundError as e:
            raise EngineUnavailable(str(e))
        self.close()
        self._stop.clear()
        self._started = time.perf_counter()
        self._thread = threading.Thread(target=self._work, daemon=True, name="local-face-swap")
        self._thread.start()

    def set_neutral(self, driver_landmarks: np.ndarray) -> None:
        pass

    def feed_camera(self, rgb: np.ndarray, landmarks: Optional[np.ndarray]) -> None:
        if landmarks is None:
            return                              # face lost: keep the last swapped picture
        self._job = (rgb, landmarks)
        self._wake.set()

    def _work(self) -> None:
        while not self._stop.is_set():
            if not self._wake.wait(0.5):
                continue
            self._wake.clear()
            job, self._job = self._job, None
            if job is None:
                continue
            rgb, lm = job
            h, w = rgb.shape[:2]
            lm = lm.astype(np.float32).copy()
            if w > WORK_WIDTH:
                k = WORK_WIDTH / w
                rgb = cv2.resize(rgb, (WORK_WIDTH, int(h * k)), interpolation=cv2.INTER_AREA)
                lm[:, :2] *= k
            t = time.perf_counter()
            try:
                self._last = self.sw.swap_face(np.ascontiguousarray(rgb), lm)
            except Exception as e:
                self.error = f"Face Swap test stopped: {e}"
                return
            ms = (time.perf_counter() - t) * 1000
            self._swap_ms = ms if self._swaps == 0 else 0.8 * self._swap_ms + 0.2 * ms
            self._swaps += 1

    def render(self, driver_landmarks: Optional[np.ndarray], params: EngineParams) -> np.ndarray:
        if self.error:
            raise RuntimeError(self.error)
        return self._last

    def close(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    @property
    def ready(self) -> bool:
        return self.sw is not None

    @property
    def calibrated(self) -> bool:
        return self.sw is not None

    @property
    def stats(self) -> dict:
        secs = max(time.perf_counter() - self._started, 1e-6)
        return {"swaps": self._swaps, "swap_ms": round(self._swap_ms),
                "updates_per_s": round(self._swaps / secs, 1) if self._swaps else 0.0}
