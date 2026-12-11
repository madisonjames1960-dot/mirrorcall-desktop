"""Face renderers used by the Cloud Face server.

LivePortraitRenderer - the real, photo-real engine (LivePortrait, MIT licence) on an NVIDIA GPU.
StubRenderer         - a tiny stand-in used only to test the connection without a GPU.

Both take the twin's face crop once (prepare) and then your face crop every frame (render),
and return the twin's face crop. The MirrorCall app pastes it back into the full photo.
"""
from __future__ import annotations

import os
import sys
import threading
from typing import Optional

import cv2
import numpy as np


class StubRenderer:
    """Not a real twin: returns the source face, tinted by the driver - proves data flows both ways."""
    name = "stub (connection test only)"
    gpu = "none"

    def __init__(self):
        self._src: Optional[np.ndarray] = None

    def prepare(self, source_rgb: np.ndarray) -> None:
        self._src = source_rgb.copy()

    def render(self, driver_rgb: np.ndarray, reset: bool = False) -> np.ndarray:
        if self._src is None:
            raise RuntimeError("no source")
        tint = driver_rgb.reshape(-1, 3).mean(0) / 255.0
        out = self._src.astype(np.float32) * (0.75 + 0.25 * tint)
        return np.clip(out, 0, 255).astype(np.uint8)


class LivePortraitRenderer:
    """Photo-real face animation with LivePortrait (code + weights: MIT licence).

    Uses only LivePortrait's own networks; face cropping is done by the MirrorCall app with
    MediaPipe, so LivePortrait's InsightFace detector (non-commercial licence) is never used.
    Motion is relative: your relaxed face (first frame after a reset) = the photo's own pose.
    """

    def __init__(self, liveportrait_dir: Optional[str] = None, device_id: int = 0, half: bool = True,
                 load_weights: bool = True):
        root = liveportrait_dir or os.environ.get("LIVEPORTRAIT_DIR", "/workspace/LivePortrait")
        if root not in sys.path:
            sys.path.insert(0, root)
        import torch  # noqa: F401  (imported here so the stub server never needs torch)
        from src.config.inference_config import InferenceConfig
        from src.live_portrait_wrapper import LivePortraitWrapper
        from src.utils.camera import get_rotation_matrix
        self._torch = torch
        self._rot = get_rotation_matrix
        cfg = InferenceConfig()
        cfg.device_id = device_id
        cfg.flag_use_half_precision = bool(half) and torch.cuda.is_available()
        cfg.flag_force_cpu = not torch.cuda.is_available()
        if not load_weights:                       # tests only: the same networks, random weights
            import src.live_portrait_wrapper as lpw
            from src.utils import helper
            classes = {"appearance_feature_extractor": helper.AppearanceFeatureExtractor,
                       "motion_extractor": helper.MotionExtractor,
                       "warping_module": helper.WarpingNetwork,
                       "spade_generator": helper.SPADEDecoder}

            def no_ckpt(ckpt_path, model_config, device, model_type):
                params = model_config["model_params"][f"{model_type}_params"]
                return classes[model_type](**params).to(device).eval()
            lpw.load_model = no_ckpt
            cfg.checkpoint_S = None
        self.w = LivePortraitWrapper(inference_cfg=cfg)
        self.gpu = torch.cuda.get_device_name(device_id) if torch.cuda.is_available() else "CPU"
        self.name = "LivePortrait"
        self._lock = threading.Lock()
        self._s = None
        self._d0 = None

    def prepare(self, source_rgb: np.ndarray) -> None:
        w = self.w
        with self._lock:
            x = w.prepare_source(source_rgb)
            info = w.get_kp_info(x)
            self._s = {
                "info": info,
                "R": self._rot(info["pitch"], info["yaw"], info["roll"]),
                "f": w.extract_feature_3d(x),
                "x": w.transform_keypoint(info),
            }
            self._d0 = None

    def render(self, driver_rgb: np.ndarray, reset: bool = False) -> np.ndarray:
        if self._s is None:
            raise RuntimeError("no source")
        w, torch = self.w, self._torch
        with self._lock, torch.no_grad():
            d = w.get_kp_info(w.prepare_source(driver_rgb))
            R_d = self._rot(d["pitch"], d["yaw"], d["roll"])
            if reset or self._d0 is None:
                self._d0 = (d, R_d)
            d0, R_d0 = self._d0
            s = self._s
            si = s["info"]
            R_new = (R_d @ R_d0.permute(0, 2, 1)) @ s["R"]
            delta = si["exp"] + (d["exp"] - d0["exp"])
            scale = si["scale"] * (d["scale"] / d0["scale"])
            t = si["t"] + (d["t"] - d0["t"])
            t[..., 2].fill_(0)
            x_d = scale * (si["kp"] @ R_new + delta) + t
            x_d = w.stitching(s["x"], x_d)
            out = w.warp_decode(s["f"], s["x"], x_d)["out"]
            return w.parse_output(out)[0]


def make_renderer(kind: Optional[str] = None):
    kind = (kind or os.environ.get("CLOUDFACE_RENDERER", "liveportrait")).lower()
    if kind == "stub":
        return StubRenderer()
    return LivePortraitRenderer()


# ---------------------------------------------------------------------------------------------
# Face Swap: your real webcam picture (body, hands, room), with the chosen face drawn over yours.
# ---------------------------------------------------------------------------------------------
class StubSwapRenderer:
    """Not a real swap: stamps a small copy of the chosen face on the frame - proves data flows."""
    name = "stub swap (connection test only)"
    gpu = "none"

    def __init__(self):
        self._src = None

    def prepare(self, source_rgb: np.ndarray) -> None:
        self._src = cv2.resize(source_rgb, (64, 64), interpolation=cv2.INTER_AREA)

    def render(self, frame_rgb: np.ndarray, reset: bool = False) -> np.ndarray:
        if self._src is None:
            raise RuntimeError("no source")
        out = frame_rgb.copy()
        h, w = out.shape[:2]
        y, x = h // 2 - 32, w // 2 - 32
        if y >= 0 and x >= 0:
            out[y:y + 64, x:x + 64] = self._src
        return out


class SwapRenderer:
    """Live face swap with InsightFace (detector) + inswapper_128 (the model Deep-Live-Cam uses).

    LICENCE: InsightFace's pretrained models, including inswapper_128, are for NON-COMMERCIAL
    research use only. This mode is for personal use; selling it needs a licence from InsightFace.
    """

    def __init__(self, model_path: Optional[str] = None, det_size: int = 640):
        import insightface
        import onnxruntime as ort
        path = model_path or os.environ.get("SWAP_MODEL", "/workspace/models/inswapper_128_fp16.onnx")
        if not os.path.exists(path):
            raise RuntimeError(f"Face swap model not found at {path} - run setup_runpod.sh")
        prov = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
        self.app = insightface.app.FaceAnalysis(name="buffalo_l", providers=prov,
                                                allowed_modules=["detection", "recognition"])
        self.app.prepare(ctx_id=0 if "CUDAExecutionProvider" in prov else -1, det_size=(det_size, det_size))
        self.swapper = insightface.model_zoo.get_model(path, providers=prov)
        self.gpu = "CUDA" if "CUDAExecutionProvider" in prov else "CPU"
        try:
            import torch
            if torch.cuda.is_available():
                self.gpu = torch.cuda.get_device_name(0)
        except Exception:
            pass
        self.name = "Face swap (inswapper_128)"
        self._lock = threading.Lock()
        self._source = None

    def prepare(self, source_rgb: np.ndarray) -> None:
        bgr = cv2.cvtColor(source_rgb, cv2.COLOR_RGB2BGR)
        with self._lock:
            faces = self.app.get(bgr)
        if not faces:
            raise ValueError("no face found in the photo")
        self._source = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))

    def render(self, frame_rgb: np.ndarray, reset: bool = False) -> np.ndarray:
        if self._source is None:
            raise RuntimeError("no source")
        bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        with self._lock:
            faces = self.app.get(bgr)
            if not faces:
                return frame_rgb                     # nobody in view: send the picture back unchanged
            target = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            out = self.swapper.get(bgr, target, self._source, paste_back=True)
        return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


MODES = ("face", "swap")


def make_renderer_for(mode: str):
    """Real renderers per mode; CLOUDFACE_RENDERER=stub gives the test stand-ins."""
    stub = os.environ.get("CLOUDFACE_RENDERER", "").lower() == "stub"
    if mode == "swap":
        return StubSwapRenderer() if stub else SwapRenderer()
    return StubRenderer() if stub else LivePortraitRenderer()
