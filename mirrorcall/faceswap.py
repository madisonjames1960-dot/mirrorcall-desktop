"""Face swap on this computer (no GPU needed) - for testing Face Swap before paying for a cloud GPU.

Uses the same AI model as Deep-Live-Cam (inswapper_128) plus ArcFace to read the chosen face,
run with onnxruntime on the normal processor. MirrorCall's own face tracking (MediaPipe) finds
the five key points, so no extra face detector is needed.

LICENCE: these two model files are for PERSONAL, NON-COMMERCIAL use only. They are downloaded
on the user's own computer, never shipped inside MirrorCall.
"""
from __future__ import annotations

import hashlib
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from .geometry import similarity
from .paths import data_dir

BASE_URL = "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/"


@dataclass(frozen=True)
class ModelFile:
    name: str
    sha256: str
    size: int


MODELS = (
    ModelFile("inswapper_128.onnx", "a290273ed497312095dac48cdef20feec9d5208298223dd01288ab202b54bea7", 555303150),
    ModelFile("arcface_w600k_r50.onnx", "f1f79dc3b0b79a69f94799af1fffebff09fbd78fd96a275fd8f0cbbea23270d1", 174388474),
)
DOWNLOAD_MB = round(sum(m.size for m in MODELS) / 1e6)

# the 5-point face position ArcFace / inswapper expect (eyes, nose, mouth corners) at 112x112
ARCFACE_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                        [41.5493, 92.3655], [70.7299, 92.2041]], np.float64)


def models_dir() -> Path:
    d = data_dir() / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d


def models_ready(root: Optional[Path] = None) -> bool:
    d = root or models_dir()
    return all((d / m.name).exists() and (d / m.name).stat().st_size == m.size for m in MODELS)


def download_models(progress: Optional[Callable[[float], None]] = None, root: Optional[Path] = None,
                    base_url: str = BASE_URL, cancel: Optional[threading.Event] = None) -> None:
    """Download both model files (about 730 MB) with a progress callback (0..1). Checks every file."""
    d = root or models_dir()
    total = sum(m.size for m in MODELS)
    done = 0
    for m in MODELS:
        dest = d / m.name
        if dest.exists() and dest.stat().st_size == m.size:
            done += m.size
            continue
        part = dest.with_suffix(".part")
        h = hashlib.sha256()
        with urllib.request.urlopen(base_url + m.name, timeout=60) as r, open(part, "wb") as f:
            while True:
                if cancel is not None and cancel.is_set():
                    raise InterruptedError("Download cancelled")
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                h.update(chunk)
                done += len(chunk)
                if progress:
                    progress(min(done / total, 1.0))
        if part.stat().st_size != m.size or h.hexdigest() != m.sha256:
            part.unlink(missing_ok=True)
            raise IOError(f"{m.name} did not download correctly. Please try again.")
        part.replace(dest)
    if progress:
        progress(1.0)


def five_points(lm: np.ndarray) -> np.ndarray:
    """Eyes, nose tip, mouth corners from MediaPipe's 478 points, in the order ArcFace uses."""
    if len(lm) > 473:
        eyes = [lm[468, :2], lm[473, :2]]
    else:
        eyes = [(lm[33, :2] + lm[133, :2]) / 2, (lm[263, :2] + lm[362, :2]) / 2]
    eyes.sort(key=lambda p: p[0])                      # image-left first
    mouth = sorted([lm[61, :2], lm[291, :2]], key=lambda p: p[0])
    return np.array([eyes[0], eyes[1], lm[4, :2], mouth[0], mouth[1]], np.float64)


def align_matrix(kps: np.ndarray, size: int) -> np.ndarray:
    """2x3 matrix: image -> aligned face crop of `size` (same rule as InsightFace's norm_crop)."""
    if size % 112 == 0:
        ratio, diff_x = size / 112.0, 0.0
    else:
        ratio, diff_x = size / 128.0, 8.0 * size / 128.0
    dst = ARCFACE_DST * ratio
    dst[:, 0] += diff_x
    m, _, _ = similarity(kps, dst)
    return m.astype(np.float32)


class LocalSwapper:
    """Swaps one chosen face onto the face in each picture. Pictures are RGB uint8."""

    def __init__(self, root: Optional[Path] = None, threads: int = 0, providers=None):
        import onnx
        import onnxruntime as ort
        from onnx import numpy_helper
        d = root or models_dir()
        if not models_ready(d):
            raise FileNotFoundError("Face Swap test files are not downloaded yet.")
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        avail = ort.get_available_providers()
        prov = [p for p in (providers or ["CPUExecutionProvider"]) if p in avail] or ["CPUExecutionProvider"]
        self.providers = prov
        self.swap = ort.InferenceSession(str(d / "inswapper_128.onnx"), opts, providers=prov)
        self.arc = ort.InferenceSession(str(d / "arcface_w600k_r50.onnx"), opts, providers=prov)
        # the swap model's built-in face-code table (last stored weight), as InsightFace reads it
        self.emap = numpy_helper.to_array(onnx.load(str(d / "inswapper_128.onnx")).graph.initializer[-1])
        self.latent: Optional[np.ndarray] = None

    def set_source(self, rgb: np.ndarray, lm: np.ndarray) -> None:
        """Read the chosen face once (from the twin photo)."""
        self.set_source_kps(rgb, five_points(lm))

    def set_source_kps(self, rgb: np.ndarray, kps: np.ndarray) -> None:
        m = align_matrix(np.asarray(kps, np.float64), 112)
        face = cv2.warpAffine(rgb, m, (112, 112), borderValue=0.0)
        blob = ((face.astype(np.float32) - 127.5) / 127.5).transpose(2, 0, 1)[None]
        emb = self.arc.run(None, {self.arc.get_inputs()[0].name: blob})[0][0]
        emb = emb / np.linalg.norm(emb)
        latent = emb.reshape(1, -1) @ self.emap
        self.latent = (latent / np.linalg.norm(latent)).astype(np.float32)

    def swap_face(self, rgb: np.ndarray, lm: np.ndarray) -> np.ndarray:
        """Return a copy of `rgb` with the chosen face drawn over the face at `lm`."""
        return self.swap_face_kps(rgb, five_points(lm))

    def swap_face_kps(self, rgb: np.ndarray, kps: np.ndarray) -> np.ndarray:
        """Same, given the five face points (eyes, nose, mouth corners) directly."""
        if self.latent is None:
            raise RuntimeError("No chosen face yet")
        m = align_matrix(np.asarray(kps, np.float64), 128)
        face = cv2.warpAffine(rgb, m, (128, 128), borderValue=0.0)
        blob = (face.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        pred = self.swap.run(None, {"target": blob, "source": self.latent})[0][0]
        fake = np.clip(pred.transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)
        return paste_back(rgb, fake, m)


def paste_back(img: np.ndarray, fake: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Blend the 128x128 swapped face back into the picture with a soft edge (InsightFace's method,
    done only inside the face's box so it stays fast on a laptop)."""
    h, w = img.shape[:2]
    im = cv2.invertAffineTransform(m)
    corners = np.array([[0, 0], [128, 0], [128, 128], [0, 128]], np.float32)
    pts = corners @ im[:, :2].T + im[:, 2]
    x0, y0 = np.floor(pts.min(0)).astype(int) - 2
    x1, y1 = np.ceil(pts.max(0)).astype(int) + 2
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return img.copy()
    im_roi = im.copy()
    im_roi[:, 2] -= (x0, y0)
    size = (x1 - x0, y1 - y0)
    fake_roi = cv2.warpAffine(fake, im_roi, size, borderValue=0.0)
    mask = cv2.warpAffine(np.full((128, 128), 255, np.uint8), im_roi, size, borderValue=0)
    mask[mask > 20] = 255
    ys, xs = np.where(mask == 255)
    if len(xs) == 0:
        return img.copy()
    msize = int(np.sqrt((ys.max() - ys.min()) * (xs.max() - xs.min())))
    k = max(msize // 10, 10)
    mask = cv2.erode(mask, np.ones((k, k), np.uint8), iterations=1)
    k = max(msize // 20, 5)
    mask = cv2.GaussianBlur(mask, (2 * k + 1, 2 * k + 1), 0)
    out = img.copy()
    roi = out[y0:y1, x0:x1]
    a = mask.astype(np.float32)[..., None] / 255.0
    out[y0:y1, x0:x1] = (a * fake_roi + (1 - a) * roi).astype(np.uint8)
    return out
