"""Cloud Face engine: photo-real face from a rented NVIDIA GPU, with Standard as the safety net.

If the cloud can't be reached at the start, MirrorCall uses Standard (pipeline handles it).
If the cloud stops answering during a call, this engine raises an error and the pipeline
switches to Standard by itself - the call keeps going.
"""
from __future__ import annotations

import time
from typing import Optional

import cv2
import numpy as np

from .. import cloud
from .base import EngineParams, EngineUnavailable, TwinEngine

MAX_REF = 960            # work size of the photo (enough for a 1280x720 call)
CONNECT_WAIT_S = 20      # free/sleeping servers can take a moment
STALL_S = 4.0            # no new face from the cloud for this long while sending -> give up


class CloudFaceEngine(TwinEngine):
    name = "cloud_face"
    title = "Cloud Face (photo-real, cloud GPU)"
    description = "Photo-real face and head, made on a powerful cloud graphics server."
    rank = 20
    needs_test = True        # only used after a real connection test passes
    STALL_S = STALL_S
    wants_camera = True      # gets your face crop from the webcam every frame

    def __init__(self, quality: str = "medium", code=None, client_factory=None, out_size: int = 384):
        self.code = code or cloud.load_code()
        if self.code is None:
            raise EngineUnavailable("No Cloud Face access code on this computer.")
        self._client_factory = client_factory or cloud.CloudClient
        self.out_size = out_size
        self.client: Optional[cloud.CloudClient] = None
        self._ref = None
        self._paste = None
        self._last = None
        self._last_fid = 0
        self._last_new = 0.0
        self._sending_since = None
        self._calibrated = False
        self._shown_sent_at: Optional[float] = None

    @classmethod
    def availability(cls) -> Optional[str]:
        c = cloud.load_code()
        if c is None:
            return "No Cloud Face access code yet."
        if c.expired:
            return "Your Cloud Face access code has expired."
        return None

    # ---------- setup ----------
    def load_reference(self, rgb: np.ndarray, landmarks: np.ndarray) -> None:
        h, w = rgb.shape[:2]
        s = min(1.0, MAX_REF / max(h, w))
        if s < 1.0:
            rgb = cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        lm = landmarks.astype(np.float32).copy()
        lm[:, :2] *= s
        self._ref = np.ascontiguousarray(rgb)
        self._last = self._ref.copy()
        m = cloud.crop_matrix(lm, cloud.SOURCE_SIZE, **cloud.SOURCE_CROP)
        self._paste = cloud.PasteBack(self._ref, m, self.out_size)
        source = cloud.crop(self._ref, m, cloud.SOURCE_SIZE)
        self.close()
        self.client = self._client_factory(self.code.server, self.code.token, out_size=self.out_size)
        if not self.client.ready.wait(CONNECT_WAIT_S) or self.client.dead:
            err = self.client.error or "The Cloud Face server did not answer."
            self.close()
            raise EngineUnavailable(err)
        self.client.send_source(source)
        if not self.client.source_ok.wait(CONNECT_WAIT_S) or self.client.dead:
            err = self.client.error or "The Cloud Face server could not use this photo."
            self.close()
            raise EngineUnavailable(err)
        self._last_new = time.perf_counter()

    def set_neutral(self, driver_landmarks: np.ndarray) -> None:
        if self.client:
            self.client.reset()
        self._calibrated = True

    # ---------- per frame ----------
    def feed_camera(self, rgb: np.ndarray, landmarks: Optional[np.ndarray]) -> None:
        if landmarks is None or self.client is None or self.client.dead:
            return
        m = cloud.crop_matrix(landmarks, cloud.DRIVER_SIZE, **cloud.DRIVER_CROP)
        if self.client.send_frame(cloud.crop(rgb, m, cloud.DRIVER_SIZE)) and self._sending_since is None:
            self._sending_since = time.perf_counter()

    def render(self, driver_landmarks: Optional[np.ndarray], params: EngineParams) -> np.ndarray:
        if self._ref is None:
            raise RuntimeError("No reference photo loaded")
        c = self.client
        if c is None or c.dead:
            raise RuntimeError(c.error if c else "Cloud Face is not connected.")
        now = time.perf_counter()
        got = c.latest()
        if got is not None and got[0] != self._last_fid:
            self._last_fid = got[0]
            self._last_new = now
            self._last = self._paste.apply(got[1])
            self._shown_sent_at = got[3] if len(got) > 3 else got[2]
        elif (driver_landmarks is not None and self._sending_since is not None
              and now - self._last_new > self.STALL_S and now - self._sending_since > self.STALL_S):
            raise RuntimeError("Cloud Face stopped answering (slow or lost internet).")
        return self._last

    @property
    def video_lag_s(self) -> float:
        """How old (vs. the webcam) the face on screen is: network round trip + GPU time.
        The pipeline holds the voice back by this much so lips and sound stay together."""
        if self._shown_sent_at is None:
            return 0.0
        return max(0.0, time.perf_counter() - self._shown_sent_at)

    def close(self) -> None:
        if self.client is not None:
            self.client.close()
            self.client = None

    @property
    def ready(self) -> bool:
        return self._ref is not None

    @property
    def calibrated(self) -> bool:
        return self._ref is not None   # motion is relative to your first frame; always usable

    @property
    def stats(self) -> dict:
        c = self.client
        if c is None:
            return {}
        return {"delay_ms": round(c.rtt_ms), "frames": c.received, "left_h": c.left_h,
                "gpu": c.info.get("gpu", "?")}
