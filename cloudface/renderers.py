"""Face Swap renderers used by the cloud Face Swap server.

SwapRenderer     - the real Face Swap on the GPU: your real webcam picture (body, hands, room), with the
                   chosen face drawn over yours.
StubSwapRenderer - a tiny stand-in used only to test the connection without a GPU.

Both take the chosen face photo once (prepare) and then each webcam picture (render).
"""
from __future__ import annotations

import os
import threading
from typing import Optional

import cv2
import numpy as np


class StubSwapRenderer:
    """Not a real swap: stamps a small copy of the chosen face between the eyes - proves data flows."""
    name = "stub swap (connection test only)"
    gpu = "none"

    def __init__(self):
        self._src = None

    def prepare(self, source_rgb: np.ndarray, kps=None) -> None:
        self._src = cv2.resize(source_rgb, (64, 64), interpolation=cv2.INTER_AREA)

    def render(self, frame_rgb: np.ndarray, reset: bool = False, kps=None, **options) -> np.ndarray:
        if self._src is None:
            raise RuntimeError("no source")
        out = frame_rgb.copy()
        h, w = out.shape[:2]
        cx, cy = (int(kps[2][0]), int(kps[2][1])) if kps is not None else (w // 2, h // 2)
        y, x = cy - 32, cx - 32
        if 0 <= y and y + 64 <= h and 0 <= x and x + 64 <= w:
            out[y:y + 64, x:x + 64] = self._src
        return out


class SwapRenderer:
    """Real Face Swap on the server: inswapper_128 + ArcFace on the GPU (onnxruntime CUDA), using the
    five face points the MirrorCall app sends with each picture - the same code as the laptop test.

    LICENCE: inswapper_128 / ArcFace are InsightFace models for NON-COMMERCIAL use only.
    """

    def __init__(self, models_dir: Optional[str] = None):
        from pathlib import Path
        from mirrorcall.faceswap import LocalSwapper
        d = Path(models_dir or os.environ.get("SWAP_MODELS_DIR", "/workspace/models"))
        self.sw = LocalSwapper(d, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.gpu = "CPU"
        if "CUDAExecutionProvider" in self.sw.providers:
            self.gpu = "CUDA"
            try:
                import torch
                if torch.cuda.is_available():
                    self.gpu = torch.cuda.get_device_name(0)
            except Exception:
                pass
        self.sw.set_quality(high=True)
        self.name = "Face swap (inswapper_128" + (" + GFPGAN sharpener)" if self.sw.sharpener_on else ")")
        self._lock = threading.Lock()

    def prepare(self, source_rgb: np.ndarray, kps=None) -> None:
        if kps is None:
            raise ValueError("no face points sent with the photo")
        with self._lock:
            self.sw.set_source_kps(source_rgb, kps)

    def render(self, frame_rgb: np.ndarray, reset: bool = False, kps=None, high: bool = True,
               keep_mouth: bool = False) -> np.ndarray:
        if kps is None:
            return frame_rgb                         # no face in view: picture goes back unchanged
        with self._lock:
            self.sw.set_quality(high=high, keep_mouth=keep_mouth)
            return self.sw.swap_face_kps(frame_rgb, kps)


def make_renderer():
    """The real Face Swap renderer; CLOUDFACE_RENDERER=stub gives the test stand-in."""
    if os.environ.get("CLOUDFACE_RENDERER", "").lower() == "stub":
        return StubSwapRenderer()
    return SwapRenderer()
