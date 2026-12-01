"""Send the twin to other apps as a webcam through the OBS Virtual Camera driver.

OBS Studio must be installed (MirrorCall-Setup installs it). OBS does not need to be running.
Zoom / Teams / Meet / browsers then show a camera called "OBS Virtual Camera".
Frames are written by MirrorCall's own code (obs_camera.py), not a third-party library.
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np

log = logging.getLogger(__name__)


class VirtualCamera:
    def __init__(self, width: int, height: int, fps: int):
        self.width, self.height, self.fps = width, height, fps
        self._cam = None
        self.error: Optional[str] = None
        self.device_name: Optional[str] = None

    def start(self) -> bool:
        from .obs_camera import ObsCameraError, ObsVirtualCamera

        try:
            cam = ObsVirtualCamera(self.width, self.height, self.fps)
            cam.open()
        except ObsCameraError as e:
            hint = ""
            if "not installed" in str(e):
                hint = " Reinstall MirrorCall, or install OBS Studio (free, obsproject.com)."
            self.error = f"Virtual camera not available: {e}.{hint}"
            log.error(self.error)
            return False
        except Exception as e:  # never crash the app
            self.error = f"Virtual camera could not start: {e}"
            log.exception("Virtual camera failed")
            return False
        self._cam = cam
        self.device_name = cam.device
        self.error = None
        return True

    def send(self, rgb: np.ndarray) -> None:
        if self._cam is None:
            return
        if rgb.shape[1] != self.width or rgb.shape[0] != self.height:
            import cv2
            rgb = cv2.resize(rgb, (self.width, self.height))
        try:
            self._cam.send(np.ascontiguousarray(rgb))
        except Exception as e:
            self.error = f"Virtual camera stopped: {e}"
            self.stop()

    def stop(self) -> None:
        if self._cam is not None:
            try:
                self._cam.close()
            except Exception:
                pass
            self._cam = None

    @property
    def running(self) -> bool:
        return self._cam is not None
