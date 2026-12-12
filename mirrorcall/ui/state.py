"""Shared app state used by all pages (settings, profiles, running session)."""
from __future__ import annotations

import logging
import threading
import time
from typing import Optional

import numpy as np

from .. import hardware, tracking, upgrades
from ..audio import AudioRouter
from ..config import Settings
from ..engines import EngineParams
from ..liveness import LiveCheck
from ..pipeline import Pipeline, PipelineConfig, open_camera
from ..profiles import ProfileManager

log = logging.getLogger(__name__)


class CameraCheck:
    """Camera + tracking used in the Studio for the live check (separate from a live session)."""

    def __init__(self, index: int):
        self.index = index
        self.check = LiveCheck()
        self.frame: Optional[np.ndarray] = None
        self.error: Optional[str] = None
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._t.start()

    def stop(self):
        self._stop.set()
        self._t.join(2)

    def _run(self):
        import cv2
        cap = open_camera(self.index)
        if cap is None:
            self.error = "Camera not found or in use by another app."
            return
        tr = tracking.FaceTracker()
        try:
            while not self._stop.is_set() and not self.check.passed and not self.check.timed_out:
                ok, bgr = cap.read()
                if not ok:
                    time.sleep(0.03)
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                lm = tr.process(rgb)
                self.check.update(tracking.metrics(lm) if lm is not None else None)
                self.frame = cv2.flip(rgb, 1)  # mirror view feels natural to the user
        finally:
            tr.close()
            cap.release()


class AppState:
    def __init__(self):
        self.settings = Settings.load()
        self.profiles = ProfileManager()
        self.hw = hardware.detect()
        self.pipeline: Optional[Pipeline] = None
        self.audio: Optional[AudioRouter] = None
        self._ref_cache = None  # (pid, rgb, lm, meta)
        self._gpus = None       # NVIDIA cards (asked once, on demand)

    # ----- engines / upgrades -----
    def nvidia(self, refresh: bool = False):
        if self._gpus is None or refresh:
            self._gpus = upgrades.nvidia_gpus()
        return self._gpus

    @property
    def gpu_key(self) -> str:
        g = self.nvidia()
        return max(g, key=lambda x: x.vram_gb).name if g else ""

    def pro_check(self, refresh: bool = False) -> "upgrades.ProCheck":
        if refresh:
            self.hw = hardware.detect()
        return upgrades.check_pro(self.hw, self.nvidia(refresh))

    def chosen_engine(self) -> Optional[str]:
        if getattr(self.settings, "face_swap_only", False):
            return upgrades.swap_engine(self.settings, self.gpu_key)
        return upgrades.best_engine(self.settings, self.gpu_key)

    # ----- profile -----
    def active_profile(self):
        pid = self.settings.active_profile
        if not pid:
            return None
        if self._ref_cache and self._ref_cache[0] == pid:
            return self._ref_cache
        try:
            rgb, lm, meta = self.profiles.load(pid)
        except Exception as e:
            log.error("Could not load profile: %s", e)
            self.settings.active_profile = None
            self.settings.save()
            return None
        self._ref_cache = (pid, rgb, lm, meta)
        return self._ref_cache

    def set_active(self, pid: Optional[str]) -> None:
        self.settings.active_profile = pid
        self._ref_cache = None
        self.settings.save()

    def engine_params(self) -> EngineParams:
        s = self.settings
        return EngineParams(expression_gain=s.expression_gain, head_motion_gain=s.head_motion_gain,
                            max_deform=s.max_head_turn, animate_face=s.animate_face)

    # ----- session -----
    def start_session(self) -> Optional[str]:
        """Returns an error message, or None when started."""
        prof = self.active_profile()
        if prof is None:
            return "Create or select a face in Twin Studio first."
        engine = self.chosen_engine()
        if engine is None:
            return ("Face Swap is not set up yet. Open Upgrades: download the free laptop files, "
                    "or add your cloud access code.")
        self.stop_session()
        s = self.settings
        cfg = PipelineConfig(camera_index=s.camera_index, fps=s.fps,
                             output_size=(s.output_width, s.output_height), quality=s.quality,
                             virtual_camera=s.virtual_camera, av_sync=s.av_sync,
                             extra_video_delay_ms=s.extra_video_delay_ms,
                             params=self.engine_params(), smoothing=s.smoothing,
                             match_light=s.match_room_light)
        cfg.disclosure_text = s.disclosure_text
        cfg.swap_only = bool(getattr(s, "face_swap_only", False))
        cfg.outfit = getattr(s, "outfit", "") or ""
        cfg.outfit_fabric = getattr(s, "outfit_fabric", "") or None
        cfg.skin_match = bool(getattr(s, "skin_match", True))
        try:
            sides = self.profiles.load_side_photos(prof[0])
        except Exception:
            sides = []
        self.pipeline = Pipeline(cfg, prof[1], prof[2], engine_name=engine, side_views=sides)
        self.audio = AudioRouter(s.mic_device, s.audio_out_device, processing=s.voice_processing,
                                 gate_db=s.noise_gate_db)
        audio_msg = None
        if s.audio_out_device:
            if self.audio.start():
                self.pipeline.set_audio_latency(self.audio.latency_s)
            else:
                audio_msg = self.audio.error
        self.pipeline.start()
        return audio_msg

    def stop_session(self) -> None:
        if self.pipeline:
            self.pipeline.stop()
            self.pipeline = None
        if self.audio:
            self.audio.stop()
            self.audio = None

    @property
    def session_running(self) -> bool:
        return self.pipeline is not None and self.pipeline.running
