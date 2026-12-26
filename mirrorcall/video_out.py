"""Send the live look to other apps as a webcam.

Main camera: "MirrorCall Camera", MirrorCall's own camera (mirror_camera.py). No OBS needed.
While OBS Studio is still installed by MirrorCall-Setup, the same picture also goes to the
"OBS Virtual Camera" (obs_camera.py), so call apps already set to that camera keep working.
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np

log = logging.getLogger(__name__)


class VirtualCamera:
    def __init__(self, width: int, height: int, fps: int, use_obs: bool = True, use_own: bool = True):
        self.width, self.height, self.fps = width, height, fps
        self.use_obs, self.use_own = use_obs, use_own
        self._own = None
        self._obs = None
        self.error: Optional[str] = None
        self.device_name: Optional[str] = None
        self.own_error: Optional[str] = None
        self.obs_error: Optional[str] = None

    def start(self) -> bool:
        names = []
        if self.use_own:
            try:
                from .mirror_camera import DEVICE_NAME, get_camera

                cam = get_camera()
                if cam.start():
                    self._own = cam
                    names.append(DEVICE_NAME)
                else:
                    self.own_error = cam.error
            except Exception as e:  # never crash the app
                self.own_error = f"MirrorCall Camera could not start: {e}"
                log.exception("MirrorCall Camera failed")
        if self.use_obs:
            self._start_obs(names)
        if not names:
            self.error = self.own_error or self.obs_error or "No camera could start"
            log.error(self.error)
            return False
        self.device_name = ", ".join(names)
        self.error = None
        return True

    def _start_obs(self, names: list) -> None:
        from .obs_camera import ObsCameraError, ObsVirtualCamera, obs_installed

        import sys

        if sys.platform != "win32":
            self.obs_error = "The OBS Virtual Camera works on Windows only"
            return
        if not obs_installed():
            # OBS is optional now: MirrorCall Camera does the job.
            self.obs_error = ("OBS Virtual Camera not available: OBS Studio is not installed. "
                              "Reinstall MirrorCall, or install OBS Studio (free, obsproject.com).")
            return
        try:
            cam = ObsVirtualCamera(self.width, self.height, self.fps)
            cam.open()
        except ObsCameraError as e:
            self.obs_error = f"OBS Virtual Camera not available: {e}."
            log.warning(self.obs_error)
            return
        except Exception as e:
            self.obs_error = f"OBS Virtual Camera could not start: {e}"
            log.exception("OBS Virtual Camera failed")
            return
        self._obs = cam
        names.append(cam.device)

    def send(self, rgb: np.ndarray) -> None:
        if self._own is not None:
            try:
                self._own.send(rgb)
            except Exception as e:
                self.own_error = f"MirrorCall Camera stopped: {e}"
                log.exception("MirrorCall Camera send failed")
                self._own = None
        if self._obs is not None:
            if rgb.shape[1] != self.width or rgb.shape[0] != self.height:
                import cv2
                rgb = cv2.resize(rgb, (self.width, self.height))
            try:
                self._obs.send(np.ascontiguousarray(rgb))
            except Exception as e:
                self.obs_error = f"OBS Virtual Camera stopped: {e}"
                try:
                    self._obs.close()
                except Exception:
                    pass
                self._obs = None
        if self._own is None and self._obs is None:
            self.error = self.own_error or self.obs_error

    def stop(self) -> None:
        # MirrorCall Camera stays on while the app is open (it shows its waiting picture);
        # only the OBS feed ends with the session.
        self._own = None
        if self._obs is not None:
            try:
                self._obs.close()
            except Exception:
                pass
            self._obs = None

    @property
    def running(self) -> bool:
        return self._own is not None or self._obs is not None
