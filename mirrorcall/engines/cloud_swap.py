"""Face Swap engine: your real webcam picture (body, hands, room) with the chosen face, from a cloud GPU.

- The chosen face is the twin photo from Twin Studio (consent + live check already done there).
- Your whole webcam picture goes to the cloud GPU, the face is swapped there, the picture comes back.
- Your real face is never shown while connecting: a "Connecting" card is shown instead.
- If the cloud stops answering, this engine raises an error and the pipeline switches to the
  Standard twin (the same photo, animated) - the call keeps going.

Personal use only: the face-swap model (inswapper_128) is licensed for non-commercial use.
"""
from __future__ import annotations

import time
from typing import Optional

import cv2
import numpy as np

from .. import cloud, faceswap
from cloudface.protocol import pack_kps
from .base import EngineParams, EngineUnavailable, TwinEngine

SEND_WIDTH = 640          # webcam picture sent to the cloud (keeps its shape); enough for a call
SEND_QUALITY = 75
MAX_PHOTO = 720
CONNECT_WAIT_S = 30       # the swap models take a moment to load on a fresh server
STALL_S = 4.0


def _placeholder(w: int = 640, h: int = 360) -> np.ndarray:
    img = np.full((h, w, 3), 24, np.uint8)
    cv2.putText(img, "Connecting to Face Swap...", (int(w * 0.16), h // 2), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (220, 220, 220), 2, cv2.LINE_AA)
    return img


class CloudSwapEngine(TwinEngine):
    name = "cloud_swap"
    title = "Face Swap (your body, new face, cloud GPU)"
    description = "Your real webcam picture with the chosen face drawn over yours. Personal use only."
    rank = 25
    needs_test = True        # only used after a real connection test passes
    wants_camera = True      # gets the whole webcam picture every frame
    real_scene = True        # the output is your real room: no light matching

    def __init__(self, quality: str = "medium", code=None, client_factory=None, options=None):
        self.options = dict(options) if options is not None else faceswap.user_options()
        self.code = code or cloud.load_code()
        if self.code is None:
            raise EngineUnavailable("No cloud access code on this computer.")
        self._client_factory = client_factory or cloud.CloudClient
        self.client: Optional[cloud.CloudClient] = None
        self._last = _placeholder()
        self._last_fid = 0
        self._last_new = 0.0
        self._sending_since = None
        self._ready = False

    @classmethod
    def availability(cls) -> Optional[str]:
        c = cloud.load_code()
        if c is None:
            return "No cloud access code yet."
        if c.expired:
            return "Your cloud access code has expired."
        return None

    # ---------- setup ----------
    def load_reference(self, rgb: np.ndarray, landmarks: np.ndarray) -> None:
        h, w = rgb.shape[:2]
        s = min(1.0, MAX_PHOTO / max(h, w))
        photo = cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else rgb
        kps = faceswap.five_points(landmarks) * s          # where the chosen face is in the photo
        self.close()
        self.client = self._client_factory(self.code.server, self.code.token, quality=SEND_QUALITY, mode="swap",
                                          options=self.options)
        if not self.client.ready.wait(CONNECT_WAIT_S) or self.client.dead:
            err = self.client.error or "The cloud server did not answer."
            self.close()
            raise EngineUnavailable(err)
        self.client.send_source(np.ascontiguousarray(photo), prefix=pack_kps(kps))
        if not self.client.source_ok.wait(CONNECT_WAIT_S) or self.client.dead:
            err = self.client.error or "The cloud server could not find a face in this photo."
            self.close()
            raise EngineUnavailable(err)
        self._last_new = time.perf_counter()
        self._ready = True

    def set_neutral(self, driver_landmarks: np.ndarray) -> None:
        pass                 # nothing to calibrate: the swap follows your real face directly

    # ---------- per frame ----------
    def feed_camera(self, rgb: np.ndarray, landmarks: Optional[np.ndarray]) -> None:
        c = self.client
        if c is None or c.dead or landmarks is None:
            return                                          # no face in view: keep the last swapped picture
        h, w = rgb.shape[:2]
        k = 1.0
        if w > SEND_WIDTH:
            k = SEND_WIDTH / w
            rgb = cv2.resize(rgb, (SEND_WIDTH, int(h * k)), interpolation=cv2.INTER_AREA)
        kps = faceswap.five_points(landmarks) * k
        if c.send_frame(np.ascontiguousarray(rgb), prefix=pack_kps(kps)) and self._sending_since is None:
            self._sending_since = time.perf_counter()

    def render(self, driver_landmarks: Optional[np.ndarray], params: EngineParams) -> np.ndarray:
        c = self.client
        if c is None or c.dead:
            raise RuntimeError(c.error if c else "Face Swap is not connected.")
        now = time.perf_counter()
        got = c.latest()
        if got is not None and got[0] != self._last_fid:
            self._last_fid = got[0]
            self._last_new = now
            self._last = got[1]
        elif (self._sending_since is not None and now - self._last_new > STALL_S
              and now - self._sending_since > STALL_S):
            raise RuntimeError("Face Swap stopped answering (slow or lost internet).")
        return self._last

    def close(self) -> None:
        if self.client is not None:
            self.client.close()
            self.client = None

    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def calibrated(self) -> bool:
        return self._ready

    @property
    def stats(self) -> dict:
        c = self.client
        if c is None:
            return {}
        return {"delay_ms": round(c.rtt_ms), "frames": c.received, "left_h": c.left_h,
                "gpu": c.info.get("gpu", "?")}
