"""The live video pipeline: camera -> face tracking -> twin engine -> sync -> outputs.

Runs in its own thread. The UI only reads the latest frames and stats, so the app stays responsive.
"""
from __future__ import annotations

import logging
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import os

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")  # quiet camera-probing messages

import cv2
import numpy as np

from . import tracking
from .compositor import Compositor
from .engines import EngineParams, create as create_engine
from .engines.lite_warp import LiteWarpEngine
from .filters import OneEuroFilter, smoothing_to_params
from .sync import DelayBuffer, SyncClock
from .video_out import VirtualCamera

log = logging.getLogger(__name__)
QUALITY_ORDER = ["low", "medium", "high"]


CALIB_TRIES = 3          # after this many failed checks the calibration is accepted anyway (never stuck)


def calibration_problem(frames) -> Optional[str]:
    """Check the frames taken as your relaxed face. Returns a plain-language reason, or None if good.

    Everything the twin does is measured against this face, so a smile, open mouth or moving head
    during calibration would make every later frame wrong by that amount.
    """
    arr = np.asarray(frames, np.float32)
    face = float(np.linalg.norm(arr[:, 10, :2] - arr[:, 152, :2], axis=1).mean()) + 1e-6
    rigid = arr[:, tracking.RIGID_POINTS, :2]
    wobble = float(np.linalg.norm(rigid - rigid.mean(0), axis=2).max()) / face
    if wobble > 0.04:
        return "Hold your head still for a moment."
    m = [tracking.metrics(f) for f in arr]
    if np.mean([x.mouth_open for x in m]) > 0.25:
        return "Close your mouth and relax your face."
    if np.mean([x.eye_open for x in m]) < 0.15:
        return "Open your eyes and look at the camera."
    if abs(np.mean([x.yaw for x in m])) > 0.35:
        return "Look straight at the camera."
    return None


def open_camera(index: int) -> Optional[cv2.VideoCapture]:
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF] if sys.platform == "win32" else [cv2.CAP_ANY]
    for b in backends:
        cap = cv2.VideoCapture(index, b)
        if cap is not None and cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ok, _ = cap.read()
            if ok:
                return cap
        if cap is not None:
            cap.release()
    return None


def list_cameras(max_index: int = 5):
    found = []
    for i in range(max_index):
        cap = open_camera(i)
        if cap is not None:
            found.append(i)
            cap.release()
        elif i >= 1:
            break  # cameras are numbered in order; stop at the first gap (probing is slow)
    return found


@dataclass
class PipelineConfig:
    camera_index: int = 0
    fps: int = 20
    output_size: tuple = (1280, 720)
    quality: str = "auto"          # auto starts at medium and adapts
    virtual_camera: bool = True
    av_sync: bool = True
    extra_video_delay_ms: int = 0
    params: EngineParams = field(default_factory=EngineParams)
    smoothing: float = 0.5
    match_light: bool = True       # twin follows changes in your room's light


@dataclass
class Stats:
    fps: float = 0.0
    track_ms: float = 0.0
    render_ms: float = 0.0
    total_ms: float = 0.0
    latency_ms: float = 0.0
    face_found: bool = False
    quality: str = "medium"
    calibrated: bool = False
    vcam: str = "off"
    status: str = "Stopped"
    error: Optional[str] = None
    engine: str = "lite"
    notice: Optional[str] = None   # e.g. "Pro stopped - switched to Standard"
    body: str = ""                 # full body: "sitting", "hand up"... ("" = face only)


class FrameSource:
    """Anything with read() -> (ok, bgr_frame) and release(). Lets tests use fake cameras."""


class Pipeline:
    def __init__(self, config: PipelineConfig, reference_rgb: np.ndarray, reference_landmarks: np.ndarray,
                 engine_name: str = "lite", source_factory: Optional[Callable[[], object]] = None,
                 side_views: Optional[list] = None, body_clips: Optional[dict] = None):
        self.cfg = config
        self._side_views = list(side_views or [])   # [(rgb, landmarks), ...] extra photos
        self._body_clips = body_clips if body_clips and "idle" in body_clips else None   # full body mode
        self._light_base: Optional[float] = None
        self.light_gain = 1.0
        self._ref = reference_rgb
        self._ref_lm = reference_landmarks
        self._engine_name = engine_name
        self._source_factory = source_factory
        self.stats = Stats()
        self.sync = SyncClock()
        self._buffer = DelayBuffer(max_items=90)
        self._compositor = Compositor(config.output_size)
        self._vcam: Optional[VirtualCamera] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._latest_out: Optional[np.ndarray] = None
        self._latest_cam: Optional[np.ndarray] = None
        self._latest_lm: Optional[np.ndarray] = None
        self._calib_request = True
        self._calib_frames = []
        self._calib_tries = 0
        self._calib_hint: Optional[str] = None
        self._filter = OneEuroFilter(*smoothing_to_params(config.smoothing))
        self.quality = "medium" if config.quality == "auto" else config.quality
        self._engine = None
        self.on_metrics: Optional[Callable[[Optional[tracking.FaceMetrics]], None]] = None
        # called with seconds to hold the voice back (Cloud Face lip-sync); set by the app
        self.set_audio_hold: Optional[Callable[[float], None]] = None
        self._audio_hold_sent = 0.0

    # ----- control -----
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="mirrorcall-video", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout)
        self._thread = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def calibrate(self) -> None:
        """Take the next ~half second of your relaxed face as the neutral pose."""
        with self._lock:
            self._calib_request = True
            self._calib_frames = []
            self._calib_tries = 0

    def update_params(self, params: EngineParams, smoothing: Optional[float] = None) -> None:
        with self._lock:
            self.cfg.params = params
            if smoothing is not None:
                self.cfg.smoothing = smoothing
                self._filter.min_cutoff, self._filter.beta = smoothing_to_params(smoothing)

    def set_audio_latency(self, seconds: float) -> None:
        self.sync.set_audio_latency(seconds)

    def latest(self):
        with self._lock:
            return self._latest_out, self._latest_cam, self._latest_lm

    # ----- internals -----
    def _wrap(self, eng):
        """Full body mode: put the live face onto the recorded body videos."""
        if self._body_clips is None:
            return eng
        from .engines.full_body import FullBodyEngine
        return FullBodyEngine(eng, self._body_clips)

    def _make_engine(self, quality: str):
        try:
            eng = self._wrap(create_engine(self._engine_name, quality))
            eng.load_reference(self._ref, self._ref_lm)
        except Exception as e:
            if self._engine_name == "lite":
                raise
            # the chosen engine can't start here: use Standard so the session still works
            log.warning("Engine %s could not start: %s", self._engine_name, e)
            self.stats.notice = f"The {self._engine_name} engine could not start, so Standard is used. ({e})"
            self._engine_name = "lite"
            eng = self._wrap(create_engine("lite", quality))
            eng.load_reference(self._ref, self._ref_lm)
        self.stats.engine = self._engine_name
        if isinstance(eng, LiteWarpEngine):
            for rgb, lm in self._side_views:
                try:
                    eng.add_view(rgb, lm)
                except Exception as e:  # a bad extra photo must never stop the session
                    log.warning("Side photo skipped: %s", e)
            if isinstance(self._engine, LiteWarpEngine):
                eng.copy_calibration_from(self._engine)
        inner_new, inner_old = getattr(eng, "inner", None), getattr(self._engine, "inner", None)
        if isinstance(inner_new, LiteWarpEngine) and isinstance(inner_old, LiteWarpEngine):
            inner_new.copy_calibration_from(inner_old)          # full body: keep calibration on quality change
        return eng

    @staticmethod
    def _face_brightness(rgb: np.ndarray, lm: np.ndarray) -> Optional[float]:
        """Average brightness of the cheeks/nose area in the camera picture."""
        pts = lm[[50, 280, 1, 4, 5, 195, 205, 425], :2]
        x0, y0 = np.maximum(pts.min(0).astype(int), 0)
        x1, y1 = pts.max(0).astype(int)
        patch = rgb[y0:y1 + 1, x0:x1 + 1]
        if patch.size < 30:
            return None
        return float(patch[::2, ::2].mean())

    def _match_light(self, twin: np.ndarray, rgb: np.ndarray, lm: Optional[np.ndarray]) -> np.ndarray:
        """Follow big changes in room light (lamp on/off, cloud), gently and within limits."""
        if not self.cfg.match_light or lm is None or self._light_base is None:
            return twin
        b = self._face_brightness(rgb, lm)
        if b is None:
            return twin
        target = float(np.clip((b / max(self._light_base, 1.0)) ** 0.6, 0.8, 1.2))
        self.light_gain += 0.05 * (target - self.light_gain)   # slow: no flicker
        if abs(self.light_gain - 1.0) < 0.015:
            return twin
        return cv2.convertScaleAbs(twin, alpha=self.light_gain, beta=0)

    def _open_source(self):
        if self._source_factory is not None:
            return self._source_factory()
        return open_camera(self.cfg.camera_index)

    def _run(self) -> None:
        self.stats = Stats(status="Starting")
        src = None
        tracker = None
        try:
            self._engine = self._make_engine(self.quality)
            self.stats.quality = self.quality
            src = self._open_source()
            if src is None:
                self.stats.status = "Error"
                self.stats.error = "Camera not found or in use by another app."
                return
            tracker = tracking.FaceTracker(static_image=False)
            if self.cfg.virtual_camera:
                w, h = self.cfg.output_size
                self._vcam = VirtualCamera(w, h, self.cfg.fps)
                if self._vcam.start():
                    self.stats.vcam = f"on ({self._vcam.device_name})"
                else:
                    self.stats.vcam = "unavailable"
                    self.stats.error = self._vcam.error
            self.stats.status = "Running"
            self._loop(src, tracker)
        except Exception as e:  # never crash the app
            log.exception("Pipeline failed")
            self.stats.status = "Error"
            self.stats.error = str(e)
        finally:
            if self._engine is not None and hasattr(self._engine, "close"):
                try:
                    self._engine.close()
                except Exception:
                    pass
            if tracker:
                tracker.close()
            if src is not None:
                try:
                    src.release()
                except Exception:
                    pass
            if self._vcam:
                self._vcam.stop()
            if self.stats.status != "Error":
                self.stats.status = "Stopped"

    def _loop(self, src, tracker) -> None:
        budget = 1.0 / self.cfg.fps
        t_fps, n_fps = time.perf_counter(), 0
        slow_since = None
        fast_since = None
        errors = 0
        no_face_since = None
        while not self._stop.is_set():
            t0 = time.perf_counter()
            ok, bgr = src.read()
            if not ok or bgr is None:
                errors += 1
                if errors > 30:
                    self.stats.status = "Error"
                    self.stats.error = "Camera stopped sending frames."
                    return
                time.sleep(0.05)
                continue
            errors = 0
            capture_ts = time.perf_counter()
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

            lm = tracker.process(rgb)
            t1 = time.perf_counter()
            self.stats.face_found = lm is not None
            metrics = tracking.metrics(lm) if lm is not None else None
            if self.on_metrics:
                try:
                    self.on_metrics(metrics)
                except Exception:
                    pass

            with self._lock:
                params = self.cfg.params
                if lm is not None:
                    lm = self._filter(lm, capture_ts)
                    if self._calib_request:
                        self._calib_frames.append(lm)
                        if len(self._calib_frames) >= 10:
                            problem = calibration_problem(self._calib_frames)
                            self._calib_tries += 1
                            if problem and self._calib_tries < CALIB_TRIES:
                                self._calib_hint = problem          # shown in the status; try again
                                self._calib_frames = []
                        if len(self._calib_frames) >= 10:
                            self._calib_hint = None
                            self._engine.set_neutral(np.mean(self._calib_frames, axis=0))
                            self._light_base = self._face_brightness(rgb, lm)
                            self.light_gain = 1.0
                            self._calib_request = False
                            self._calib_frames = []
                    no_face_since = None
                else:
                    no_face_since = no_face_since or capture_ts
            self.stats.calibrated = self._engine.calibrated

            if getattr(self._engine, "wants_camera", False):
                try:
                    self._engine.feed_camera(rgb, lm)
                except Exception as e:
                    log.warning("feed_camera failed: %s", e)
            try:
                twin = self._engine.render(lm, params)
            except Exception as e:
                twin = self._fallback_render(e, lm, params)
            twin = self._match_light(twin, rgb, lm)
            self.stats.body = getattr(self._engine, "body_state", "") if self._body_clips else ""
            t2 = time.perf_counter()
            out = self._compositor.compose(twin, label=True,   # disclosure tag always on
                                           tag=getattr(self.cfg, "disclosure_text", "Digital twin"))
            self.sync.observe_video(capture_ts)
            self.sync.observe_engine_lag(getattr(self._engine, "video_lag_s", 0.0) or 0.0)
            hold = self.sync.audio_hold_s if self.cfg.av_sync else 0.0
            if self.set_audio_hold and abs(hold - self._audio_hold_sent) > 0.03:   # only real changes: no clicks
                try:
                    self.set_audio_hold(hold)
                    self._audio_hold_sent = hold
                except Exception as e:
                    log.warning("audio hold failed: %s", e)
            self.sync.extra_s = self.cfg.extra_video_delay_ms / 1000.0
            if self.cfg.av_sync:
                self._buffer.push(capture_ts, out)
                send = self._buffer.pop(time.perf_counter(), self.sync.pop_delay_s)
            else:
                send = out
            if send is not None and self._vcam is not None and self._vcam.running:
                self._vcam.send(send)
            with self._lock:
                self._latest_out = send if send is not None else out
                self._latest_cam = rgb
                self._latest_lm = lm

            t3 = time.perf_counter()
            a = 0.2
            self.stats.track_ms += a * ((t1 - t0) * 1000 - self.stats.track_ms)
            self.stats.render_ms += a * ((t2 - t1) * 1000 - self.stats.render_ms)
            self.stats.total_ms += a * ((t3 - t0) * 1000 - self.stats.total_ms)
            self.stats.latency_ms = self.sync.end_to_end_ms
            if no_face_since and capture_ts - no_face_since > 1.0:
                self.stats.status = "Running - face not found (look at the camera)"
            elif not self.stats.calibrated:
                self.stats.status = ("Running - calibrating: " + self._calib_hint if self._calib_hint
                                     else "Running - calibrating (relax your face, look straight)")
            else:
                self.stats.status = "Running"
            n_fps += 1
            if t3 - t_fps >= 1.0:
                self.stats.fps = n_fps / (t3 - t_fps)
                t_fps, n_fps = t3, 0

            # adaptive quality: step down if we can't keep up, up if there is lots of headroom
            if self.cfg.quality == "auto":
                busy = (t3 - t0) / budget
                now = t3
                if busy > 0.9:
                    slow_since = slow_since or now
                    fast_since = None
                    if now - slow_since > 3.0:
                        self._change_quality(-1)
                        slow_since = None
                elif busy < 0.4:
                    fast_since = fast_since or now
                    slow_since = None
                    if now - fast_since > 10.0:
                        self._change_quality(+1)
                        fast_since = None
                else:
                    slow_since = fast_since = None

            spare = budget - (time.perf_counter() - t0)
            if spare > 0:
                self._stop.wait(spare)

    def _fallback_render(self, err: Exception, lm, params):
        """An engine failed in the middle of a call: switch to Standard and keep going."""
        log.exception("Engine %s failed", self._engine_name)
        if self._engine_name == "lite":
            raise err
        failed = self._engine_name
        old = self._engine
        self._engine_name = "lite"
        if hasattr(old, "close"):
            try:
                old.close()
            except Exception:
                pass
        self._engine = self._make_engine(self.quality)
        if lm is not None:
            self._engine.set_neutral(lm)       # instant calibration from your current face
        self.stats.notice = f"The {failed} engine stopped working, so MirrorCall switched to Standard. Your call continues."
        return self._engine.render(lm, params)

    def _change_quality(self, step: int) -> None:
        if self._engine_name != "lite":
            return                      # quality steps are for Standard only (cloud engines manage their own)
        i = QUALITY_ORDER.index(self.quality) + step
        if 0 <= i < len(QUALITY_ORDER):
            self.quality = QUALITY_ORDER[i]
            self._engine = self._make_engine(self.quality)
            self._compositor.reset()
            self.stats.quality = self.quality
            log.info("Quality changed to %s", self.quality)
