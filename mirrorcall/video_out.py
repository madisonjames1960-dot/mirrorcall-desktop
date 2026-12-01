"""Send the twin to other apps as a webcam via the free OBS Virtual Camera driver.

You only need OBS Studio installed once (free). OBS does not need to be running.
Zoom / Teams / Meet / Skype then show a camera called "OBS Virtual Camera".
"""
from __future__ import annotations

import logging
import sys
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
        try:
            import pyvirtualcam
        except Exception as e:
            self.error = f"pyvirtualcam not installed: {e}"
            return False
        backend = "obs" if sys.platform == "win32" else None
        try:
            self._cam = pyvirtualcam.Camera(self.width, self.height, self.fps, backend=backend,
                                            fmt=pyvirtualcam.PixelFormat.RGB)
            self.device_name = self._cam.device
            self.error = None
            return True
        except Exception as e:
            self.error = ("Virtual camera not found. Install OBS Studio (free, obsproject.com), "
                          "open it once, then try again. Details: " + str(e))
            log.error(self.error)
            self._cam = None
            return False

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
