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

    # ----- Face Swap / Full Look -----
    def chosen_engine(self) -> Optional[str]:
        return upgrades.swap_engine(self.settings)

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

    def background_image(self):
        """The saved background picture (RGB), or None to show the real room."""
        if not self.settings.custom_background:
            return None
        from ..background import load_saved
        img = load_saved()
        if img is None:                      # file gone: fall back to the real room
            self.settings.custom_background = False
            self.settings.save()
        return img

    def background_mode(self) -> str:
        """room / blur / world / picture."""
        m = self.settings.background_mode
        if m in ("blur", "world"):
            return m
        return "picture" if self.settings.custom_background else "room"

    def background_config(self):
        """(mode, picture, framing) for what is behind you; a lost picture or scene falls back to your room."""
        mode = self.background_mode()
        if mode == "picture":
            img = self.background_image()
            return ("picture", img, None) if img is not None else ("room", None, None)
        if mode == "world":
            from .. import worlds
            from ..background import read_image
            sc = worlds.scene(self.settings.world_key) or next(iter(worlds.scenes()), None)
            img = read_image(sc.path) if sc else None
            if img is None:
                return "room", None, None
            return "world", img, worlds.fit_for(sc.key)
        return mode, None, None

    def engine_params(self) -> EngineParams:
        return EngineParams()

    # ----- session -----
    def start_session(self) -> Optional[str]:
        """Returns an error message, or None when started."""
        prof = self.active_profile()
        if prof is None:
            return "Add your photo in Twin Studio first."
        engine = self.chosen_engine()
        if engine is None:
            return "Full Look is not ready. " + (upgrades.full_look_problem(self.settings) or "")
        self.stop_session()
        s = self.settings
        bg_mode, bg_img, bg_fit = self.background_config()
        cfg = PipelineConfig(camera_index=s.camera_index, fps=s.fps,
                             output_size=(s.output_width, s.output_height),
                             virtual_camera=s.virtual_camera, av_sync=s.av_sync,
                             extra_video_delay_ms=s.extra_video_delay_ms,
                             params=self.engine_params(), smoothing=s.smoothing,
                             skin_match=bool(s.skin_match), disclosure_text=s.disclosure_text,
                             disclosure_corner=s.disclosure_corner,
                             background=bg_img, background_mode=bg_mode, world_fit=bg_fit)
        self.pipeline = Pipeline(cfg, prof[1], prof[2], engine_name=engine)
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

    def live_elsewhere(self) -> bool:
        """Full Look on for this account in a browser or on another PC (only asked for MirrorCall minutes)."""
        from .. import account
        return account.live_elsewhere(timeout=8)

    @property
    def session_running(self) -> bool:
        return self.pipeline is not None and self.pipeline.running
