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
# face sharpener (GFPGAN 1.4, the one Deep-Live-Cam uses) - optional extra download for "High quality"
ENHANCER = ModelFile("gfpgan_1.4.onnx", "accc4757b26bdb89b32b4d3500d4f79c9dff97c1dd7c7104bf9dcb95e3311385", 340299087)
ENHANCER_MB = round(ENHANCER.size / 1e6)
# where the 5 face points sit in the sharpener's 512x512 face picture (FFHQ framing)
FFHQ_512 = np.array([[0.37691676, 0.46864664], [0.62285697, 0.46912813], [0.50123859, 0.61331904],
                     [0.39308822, 0.72541100], [0.61150205, 0.72490465]], np.float64) * 512

# the 5-point face position ArcFace / inswapper expect (eyes, nose, mouth corners) at 112x112
ARCFACE_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                        [41.5493, 92.3655], [70.7299, 92.2041]], np.float64)


def models_dir() -> Path:
    d = data_dir() / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d


def models_ready(root: Optional[Path] = None, files=None) -> bool:
    d = root or models_dir()
    files = MODELS if files is None else files
    return all((d / m.name).exists() and (d / m.name).stat().st_size == m.size for m in files)


def enhancer_ready(root: Optional[Path] = None) -> bool:
    return models_ready(root, (ENHANCER,))


def download_models(progress: Optional[Callable[[float], None]] = None, root: Optional[Path] = None,
                    base_url: str = BASE_URL, cancel: Optional[threading.Event] = None,
                    files=None) -> None:
    """Download model files (swap: about 730 MB) with a progress callback (0..1). Checks every file."""
    d = root or models_dir()
    files = MODELS if files is None else files
    total = sum(m.size for m in files)
    done = 0
    for m in files:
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


ALL_FILES = MODELS + (ENHANCER,)
ALL_MB = round(sum(m.size for m in ALL_FILES) / 1e6)


def user_options() -> dict:
    """The Face Swap look the user chose (Upgrades page)."""
    try:
        from .config import Settings
        s = Settings.load()
        return {"high": bool(getattr(s, "swap_high_quality", True)),
                "keep_mouth": bool(getattr(s, "swap_keep_mouth", False))}
    except Exception:
        return {"high": True, "keep_mouth": False}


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


# ---------- read the swap model's face-code table without the onnx package ----------
def _varint(buf, i):
    shift = result = 0
    while True:
        b = buf[i]
        i += 1
        result |= (b & 0x7F) << shift
        if b < 0x80:
            return result, i
        shift += 7


def _fields(buf, start=0, end=None):
    """Walk protobuf fields: yields (field number, wire type, value or (start, end) for bytes)."""
    i, end = start, len(buf) if end is None else end
    while i < end:
        key, i = _varint(buf, i)
        num, wt = key >> 3, key & 7
        if wt == 0:
            v, i = _varint(buf, i)
            yield num, wt, v
        elif wt == 2:
            n, i = _varint(buf, i)
            yield num, wt, (i, i + n)
            i += n
        elif wt == 1:
            yield num, wt, None
            i += 8
        elif wt == 5:
            yield num, wt, None
            i += 4
        else:
            raise ValueError("unsupported model file layout")


def read_emap(model_path) -> np.ndarray:
    """The last stored weight of inswapper_128.onnx (its face-code table), as InsightFace reads it.
    ONNX files are protobuf: ModelProto.graph (7) -> GraphProto.initializer (5) -> TensorProto."""
    buf = memoryview(Path(model_path).read_bytes())
    graph = next(v for n, w, v in _fields(buf) if n == 7 and w == 2)
    last = None
    for n, w, v in _fields(buf, *graph):
        if n == 5 and w == 2:
            last = v
    if last is None:
        raise ValueError("no stored weights found in the swap model")
    dims, dtype, raw, floats = [], None, None, None
    for n, w, v in _fields(buf, *last):
        if n == 1:
            if w == 0:
                dims.append(v)
            else:                                  # packed dims
                j, e = v
                while j < e:
                    d, j = _varint(buf, j)
                    dims.append(d)
        elif n == 2 and w == 0:
            dtype = v
        elif n == 9 and w == 2:
            raw = v
        elif n == 4 and w == 2:
            floats = v
    if dtype not in (None, 1):                      # 1 = float32
        raise ValueError(f"unexpected weight type {dtype}")
    data = raw or floats
    if data is None:
        raise ValueError("the swap model's weight table is empty")
    arr = np.frombuffer(buf[data[0]:data[1]], dtype="<f4").copy()
    return arr.reshape(dims) if dims else arr


class LocalSwapper:
    """Swaps one chosen face onto the face in each picture. Pictures are RGB uint8."""

    def __init__(self, root: Optional[Path] = None, threads: int = 0, providers=None):
        import onnxruntime as ort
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
        self.emap = read_emap(d / "inswapper_128.onnx")
        self.latent: Optional[np.ndarray] = None
        self._d, self._opts, self._prov = d, opts, prov
        self.enh = None
        # quality options (see set_quality)
        self.high = False          # sharper swap (4x detail) + face sharpener
        self.keep_mouth = False    # show the real mouth (teeth, tongue) inside the new face
        self.color = True          # match skin tone/light to the room

    def set_quality(self, high: Optional[bool] = None, keep_mouth: Optional[bool] = None,
                    color: Optional[bool] = None) -> None:
        """high=True: swap at 256 detail ("pixel boost") and sharpen with GFPGAN (if downloaded)."""
        if high is not None:
            self.high = bool(high)
            if self.high and self.enh is None and enhancer_ready(self._d):
                import onnxruntime as ort
                self.enh = ort.InferenceSession(str(self._d / ENHANCER.name), self._opts, providers=self._prov)
        if keep_mouth is not None:
            self.keep_mouth = bool(keep_mouth)
        if color is not None:
            self.color = bool(color)

    @property
    def sharpener_on(self) -> bool:
        return self.high and self.enh is not None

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
        kps = np.asarray(kps, np.float64)
        size = 256 if self.high else 128
        m = align_matrix(kps, size)
        crop = cv2.warpAffine(rgb, m, (size, size), borderMode=cv2.BORDER_REPLICATE)
        if size == 128:
            fake = self._swap128(crop)
        else:                                  # "pixel boost": 4 interleaved 128 pictures -> 256 detail
            fake = np.empty_like(crop)
            for i in (0, 1):
                for j in (0, 1):
                    fake[i::2, j::2] = self._swap128(np.ascontiguousarray(crop[i::2, j::2]))
        if self.color:
            fake = color_match(fake, crop)
        out = paste_aligned(rgb, fake, m, swap_mask(size, self.keep_mouth))
        if self.sharpener_on:
            out = self._sharpen(out, kps)
        return out

    def _swap128(self, face: np.ndarray) -> np.ndarray:
        blob = (face.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        pred = self.swap.run(None, {"target": blob, "source": self.latent})[0][0]
        return np.clip(pred.transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)

    def _sharpen(self, img: np.ndarray, kps: np.ndarray, strength: float = 0.8) -> np.ndarray:
        """GFPGAN face sharpener: adds back eye, teeth and skin detail."""
        m, _, _ = similarity(kps, FFHQ_512)
        m = m.astype(np.float32)
        crop = cv2.warpAffine(img, m, (512, 512), borderMode=cv2.BORDER_REFLECT_101)
        blob = ((crop.astype(np.float32) / 127.5) - 1.0).transpose(2, 0, 1)[None]
        pred = self.enh.run(None, {self.enh.get_inputs()[0].name: blob})[0][0]
        sharp = np.clip((pred.transpose(1, 2, 0) + 1.0) * 127.5, 0, 255).astype(np.uint8)
        if self.keep_mouth:      # keep the real mouth exactly as the swap step left it
            hole = _mouth_hole(512, FFHQ_512)
        else:
            hole = None
        return paste_aligned(img, sharp, m, box_mask(512, hole) * strength)


def _feather(mask: np.ndarray, sigma: float) -> np.ndarray:
    k = int(sigma * 3) * 2 + 1
    return cv2.GaussianBlur(mask, (k, k), sigma)


def _mouth_hole(size: int, dst: np.ndarray) -> np.ndarray:
    """Soft oval (1 = keep the real picture) around the mouth, from where the mouth corners sit."""
    l, r = dst[3], dst[4]
    c = (l + r) / 2 + np.array([0, 0.012 * size])
    half_w = np.linalg.norm(r - l) * 0.62
    hole = np.zeros((size, size), np.float32)
    cv2.ellipse(hole, (int(c[0]), int(c[1])), (int(half_w), int(half_w * 0.62)), 0, 0, 360, 1.0, -1,
                cv2.LINE_AA)
    return _feather(hole, size * 0.025)


def box_mask(size: int, hole: Optional[np.ndarray] = None, pad: float = 0.1, blur: float = 0.05) -> np.ndarray:
    """Face area of an aligned face picture with soft edges (0..1). `hole` areas keep the real picture."""
    m = np.zeros((size, size), np.float32)
    p = int(size * pad)
    m[p:size - p, p:size - p] = 1.0
    m = _feather(m, size * blur)
    if hole is not None:
        m *= 1.0 - hole
    return m


def swap_mask(size: int, keep_mouth: bool = False) -> np.ndarray:
    hole = None
    if keep_mouth:
        ratio, dx = size / 128.0, 8.0 * size / 128.0
        dst = ARCFACE_DST * ratio
        dst[:, 0] += dx
        hole = _mouth_hole(size, dst)
    return box_mask(size, hole)


def color_match(fake: np.ndarray, real: np.ndarray) -> np.ndarray:
    """Match the new face's brightness to the room's light (the chosen face keeps its own skin colour)."""
    s = fake.shape[0]
    c = slice(int(s * 0.3), int(s * 0.75)), slice(int(s * 0.3), int(s * 0.7))
    f = cv2.cvtColor(fake, cv2.COLOR_RGB2LAB).astype(np.float32)
    r = cv2.cvtColor(real, cv2.COLOR_RGB2LAB).astype(np.float32)
    shift = r[c].reshape(-1, 3).mean(0) - f[c].reshape(-1, 3).mean(0)
    shift[0] *= 0.5                                   # room light only ...
    shift[1:] = 0.0                                   # ... the chosen face keeps its own skin colour
    f += np.clip(shift, -25, 25)
    return cv2.cvtColor(np.clip(f, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


def paste_aligned(img: np.ndarray, face: np.ndarray, m: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Put an aligned face picture back into the picture, blended by `mask` (0..1, aligned space).
    Done only inside the face's box so it stays fast on a laptop."""
    h, w = img.shape[:2]
    size = face.shape[0]
    im = cv2.invertAffineTransform(m)
    corners = np.array([[0, 0], [size, 0], [size, size], [0, size]], np.float32)
    pts = corners @ im[:, :2].T + im[:, 2]
    x0, y0 = np.floor(pts.min(0)).astype(int) - 2
    x1, y1 = np.ceil(pts.max(0)).astype(int) + 2
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return img.copy()
    im_roi = im.copy()
    im_roi[:, 2] -= (x0, y0)
    roi_size = (x1 - x0, y1 - y0)
    face_roi = cv2.warpAffine(face, im_roi, roi_size, flags=cv2.INTER_LINEAR, borderValue=0.0)
    a = cv2.warpAffine(mask.astype(np.float32), im_roi, roi_size, borderValue=0.0)[..., None]
    out = img.copy()
    roi = out[y0:y1, x0:x1].astype(np.float32)
    out[y0:y1, x0:x1] = np.clip(a * face_roi + (1 - a) * roi + 0.5, 0, 255).astype(np.uint8)
    return out


def paste_back(img: np.ndarray, fake: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Kept for older callers: blend a 128x128 swapped face back with soft edges."""
    return paste_aligned(img, fake, m, swap_mask(fake.shape[0]))
