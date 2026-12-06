"""Face renderers used by the Cloud Face server.

LivePortraitRenderer - the real, photo-real engine (LivePortrait, MIT licence) on an NVIDIA GPU.
StubRenderer         - a tiny stand-in used only to test the connection without a GPU.

Both take the twin's face crop once (prepare) and then your face crop every frame (render),
and return the twin's face crop. The MirrorCall app pastes it back into the full photo.

The AI models are loaded once and shared; every connected customer gets their OWN session
(renderer.session()) holding their photo and motion state, so two people on the same GPU can never
see each other's face.
"""
from __future__ import annotations

import math
import os
import sys
import threading
import time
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

    def session(self, smooth: bool = True) -> "StubRenderer":
        return StubRenderer()

    def render(self, driver_rgb: np.ndarray, reset: bool = False, t: Optional[float] = None) -> np.ndarray:
        if self._src is None:
            raise RuntimeError("no source")
        tint = driver_rgb.reshape(-1, 3).mean(0) / 255.0
        out = self._src.astype(np.float32) * (0.75 + 0.25 * tint)
        return np.clip(out, 0, 255).astype(np.uint8)


class MotionSmoother:
    """One Euro filter on LivePortrait's motion numbers (head angles, expression, position, scale).

    Smoothing the motion (not the picture) removes frame-to-frame shimmer while keeping fast
    moves sharp: the filter relaxes automatically when the face moves quickly.
    """
    KEYS = ("pitch", "yaw", "roll", "exp", "t", "scale")

    # how fast the filter relaxes with speed; head angles are in degrees, the rest are small numbers
    BETA = {"pitch": 0.005, "yaw": 0.005, "roll": 0.005, "exp": 0.5, "t": 0.5, "scale": 0.5}

    def __init__(self, min_cutoff: float = 1.0, d_cutoff: float = 1.0):
        self.min_cutoff, self.d_cutoff = min_cutoff, d_cutoff
        self._x = self._dx = None
        self._t = None

    def reset(self) -> None:
        self._x = self._dx = self._t = None

    @staticmethod
    def _alpha(cutoff, dt):
        return 1.0 / (1.0 + 1.0 / (2 * math.pi * cutoff * dt))

    def __call__(self, d: dict, now: Optional[float] = None) -> dict:
        now = time.perf_counter() if now is None else now
        x = {k: d[k].clone() for k in self.KEYS}
        if self._x is None:
            self._x, self._dx, self._t = x, {k: v * 0 for k, v in x.items()}, now
            return {**d, **x}
        dt = max(now - self._t, 1e-3)
        self._t = now
        out = {}
        for k in self.KEYS:
            dx = (x[k] - self._x[k]) / dt
            a_d = self._alpha(self.d_cutoff, dt)
            self._dx[k] = a_d * dx + (1 - a_d) * self._dx[k]
            cutoff = self.min_cutoff + self.BETA[k] * self._dx[k].abs()
            a = 1.0 / (1.0 + 1.0 / (2 * math.pi * cutoff * dt))
            self._x[k] = a * x[k] + (1 - a) * self._x[k]
            out[k] = self._x[k]
        return {**d, **out}


class LivePortraitRenderer:
    """Photo-real face animation with LivePortrait (code + weights: MIT licence).

    Uses only LivePortrait's own networks; face cropping is done by the MirrorCall app with
    MediaPipe, so LivePortrait's InsightFace detector (non-commercial licence) is never used.
    Motion is relative: your relaxed face (first frame after a reset) = the photo's own pose.
    """

    def __init__(self, liveportrait_dir: Optional[str] = None, device_id: int = 0, half: bool = True,
                 load_weights: bool = True, smooth: Optional[bool] = None):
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
        self._lock = threading.Lock()              # one frame at a time on the GPU
        # motion smoothing default: env CLOUDFACE_SMOOTH (on unless set to 0)
        if smooth is None:
            smooth = os.environ.get("CLOUDFACE_SMOOTH", "1") != "0"
        self._default = LivePortraitSession(self, smooth)

    def session(self, smooth: Optional[bool] = None) -> "LivePortraitSession":
        """A private state for one customer/call, sharing the loaded models."""
        return LivePortraitSession(self, self._default.smoother is not None if smooth is None else smooth)

    # single-user use (tests, Phase A): the default session
    @property
    def smoother(self):
        return self._default.smoother

    @property
    def timings(self) -> dict:
        return self._default.timings

    def prepare(self, source_rgb: np.ndarray) -> None:
        self._default.prepare(source_rgb)

    def render(self, driver_rgb: np.ndarray, reset: bool = False, t: Optional[float] = None) -> np.ndarray:
        return self._default.render(driver_rgb, reset, t)


class LivePortraitSession:
    """One customer's photo + motion state. Uses the shared models of a LivePortraitRenderer."""

    def __init__(self, parent: LivePortraitRenderer, smooth: bool):
        self.p = parent
        self._s = None
        self._d0 = None
        self.smoother = MotionSmoother() if smooth else None
        self.timings = {}

    def prepare(self, source_rgb: np.ndarray) -> None:
        p, w = self.p, self.p.w
        with p._lock, p._torch.no_grad():
            x = w.prepare_source(source_rgb)
            info = w.get_kp_info(x)
            self._s = {
                "info": info,
                "R": p._rot(info["pitch"], info["yaw"], info["roll"]),
                "f": w.extract_feature_3d(x),
                "x": w.transform_keypoint(info),
            }
            self._d0 = None

    def render(self, driver_rgb: np.ndarray, reset: bool = False, t: Optional[float] = None) -> np.ndarray:
        """t: the camera time of this frame (seconds). Live calls leave it out (clock time is used);
        offline tests pass it, so smoothing behaves like in a real call however slow the machine is."""
        if self._s is None:
            raise RuntimeError("no source")
        p = self.p
        w, torch = p.w, p._torch
        cuda = torch.cuda.is_available()

        def tick():
            if cuda:
                torch.cuda.synchronize()
            return time.perf_counter()
        with p._lock, torch.no_grad():
            t0 = tick()
            d = w.get_kp_info(w.prepare_source(driver_rgb))
            t1 = tick()
            if self.smoother is not None:
                if reset or self._d0 is None:
                    self.smoother.reset()
                d = self.smoother(d, t)
            R_d = p._rot(d["pitch"], d["yaw"], d["roll"])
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
            t2 = tick()
            out = w.warp_decode(s["f"], s["x"], x_d)["out"]
            t3 = tick()
            img = w.parse_output(out)[0]
            t4 = tick()
            self.timings = {"motion_ms": (t1 - t0) * 1000, "keypoints_ms": (t2 - t1) * 1000,
                            "warp_decode_ms": (t3 - t2) * 1000, "output_ms": (t4 - t3) * 1000,
                            "total_ms": (t4 - t0) * 1000}
            return img


def make_renderer(kind: Optional[str] = None):
    kind = (kind or os.environ.get("CLOUDFACE_RENDERER", "liveportrait")).lower()
    if kind == "stub":
        return StubRenderer()
    return LivePortraitRenderer()
