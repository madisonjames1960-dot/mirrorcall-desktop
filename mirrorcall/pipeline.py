"""The live video pipeline: camera -> face tracking -> Full Look -> your background -> sync -> outputs.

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
from .background import Backdrop
from .compositor import Compositor
from .engines import EngineParams, create as create_engine
from .engines.hold import HoldEngine
from .filters import OneEuroFilter, smoothing_to_params
from .sync import DelayBuffer, SyncClock
from .video_out import VirtualCamera

log = logging.getLogger(__name__)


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
    virtual_camera: bool = True
    av_sync: bool = True
    extra_video_delay_ms: int = 0
    params: EngineParams = field(default_factory=EngineParams)
    smoothing: float = 0.5
    skin_match: bool = True        # Face Swap: neck, arms and hands take the reference photo's skin colour
    disclosure_text: str = "Digital twin"
    disclosure_corner: str = "top-right"
    background: Optional[np.ndarray] = None   # the picture behind you (RGB): your own or a Virtual World
    background_mode: str = ""                 # room / blur / picture / world ("" = picture if background else room)
    world_fit: object = None                  # how a Virtual World is framed (worlds.Fit)


@dataclass
class Stats:
    fps: float = 0.0
    track_ms: float = 0.0
    render_ms: float = 0.0
    total_ms: float = 0.0
    latency_ms: float = 0.0
    face_found: bool = False
    calibrated: bool = False       # the engine is connected and sending pictures
    vcam: str = "off"
    status: str = "Stopped"
    error: Optional[str] = None
    engine: str = ""
    notice: Optional[str] = None   # e.g. "Face Swap connection lost - reconnecting"


class FrameSource:
    """Anything with read() -> (ok, bgr_frame) and release(). Lets tests use fake cameras."""


class Pipeline:
    def __init__(self, config: PipelineConfig, reference_rgb: np.ndarray, reference_landmarks: np.ndarray,
                 engine_name: str = "full_look", source_factory: Optional[Callable[[], object]] = None):
        self.cfg = config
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
        self._filter = OneEuroFilter(*smoothing_to_params(config.smoothing))
        self._engine = None
        self._body = None                 # skin match worker (Face Swap)
        self._body_in = None
        self._held: Optional[str] = None  # Face Swap engine we are reconnecting to
        self._swap_in = None              # reconnected engine, ready to use
        self._last_good: Optional[np.ndarray] = None
        self._backdrop = Backdrop()
        self._backdrop.set_mode(*self._bg_args(config.background_mode, config.background, config.world_fit))
        self._bg_in = None                # last picture the background was put behind
        self._bg_out = None
        self._nframe = 0
        self.on_metrics: Optional[Callable[[Optional[tracking.FaceMetrics]], None]] = None
        self.recorder = None              # Record a video: gets every picture others see (recorder.Recorder)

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

    @property
    def look_showing(self) -> bool:
        """True once Full Look sends your look back (not the "Connecting" or "Reconnecting" picture)."""
        eng = self._engine
        if eng is None or self._engine_name == "hold" or getattr(eng, "name", "") == "hold":
            return False
        try:
            return int(eng.stats.get("frames", 0)) > 0
        except Exception:
            return False

    def update_params(self, params: EngineParams, smoothing: Optional[float] = None) -> None:
        with self._lock:
            self.cfg.params = params
            if smoothing is not None:
                self.cfg.smoothing = smoothing
                self._filter.min_cutoff, self._filter.beta = smoothing_to_params(smoothing)

    @staticmethod
    def _bg_args(mode, image, fit):
        if not mode:
            mode = "picture" if image is not None else "room"
        return mode, image, fit

    def set_background(self, rgb: Optional[np.ndarray]) -> None:
        """Change the background picture during a call (None = your real room). Shows on the next picture."""
        self.set_backdrop("picture" if rgb is not None else "room", rgb)

    def set_backdrop(self, mode: str, image: Optional[np.ndarray] = None, fit=None) -> None:
        """What is behind you, during a call: room, blur, picture or world. Shows on the next picture."""
        self.cfg.background, self.cfg.background_mode, self.cfg.world_fit = image, mode, fit
        self._backdrop.set_mode(*self._bg_args(mode, image, fit))
        self._bg_in = None

    def set_audio_latency(self, seconds: float) -> None:
        self.sync.set_audio_latency(seconds)

    def latest(self):
        with self._lock:
            return self._latest_out, self._latest_cam, self._latest_lm

    # ----- internals -----
    def _make_engine(self):
        try:
            eng = create_engine(self._engine_name)
            eng.load_reference(self._ref, self._ref_lm)
        except Exception as e:
            # never show the real face: hold a "Connecting" picture and keep trying in the background
            log.warning("%s could not start: %s", self._engine_name, e)
            return self._hold(self._engine_name, f"Full Look could not connect yet - retrying. ({e})",
                              "Connecting to Face Swap...")
        self.stats.engine = self._engine_name
        return eng

    def _open_source(self):
        if self._source_factory is not None:
            return self._source_factory()
        return open_camera(self.cfg.camera_index)

    def _run(self) -> None:
        self.stats = Stats(status="Starting")
        src = None
        tracker = None
        try:
            self._engine = self._make_engine()
            self._setup_body()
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
            self._held = None
            self._backdrop.close()
            if self._body is not None:
                self._body.close()
                self._body = None
            if self._swap_in is not None:
                try:
                    self._swap_in.close()
                except Exception:
                    pass
                self._swap_in = None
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
                    no_face_since = None
                else:
                    no_face_since = no_face_since or capture_ts

            self._nframe += 1
            if self._swap_in is not None:
                self._use_reconnected()
            if getattr(self._engine, "wants_camera", False):
                try:
                    self._engine.feed_camera(rgb, lm)
                except Exception as e:
                    log.warning("feed_camera failed: %s", e)
            try:
                twin = self._engine.render(lm, params)
            except Exception as e:
                twin = self._fallback_render(e, lm, params)
            self.stats.calibrated = self._engine_name != "hold" and bool(self._engine.calibrated)
            if self._engine_name != "hold":
                twin = self._style_body(twin, rgb, lm)
                twin = self._put_background(twin)
                self._last_good = twin
            t2 = time.perf_counter()
            out = self._compositor.compose(twin, label=True,   # disclosure tag always on
                                           tag=getattr(self.cfg, "disclosure_text", "Digital twin"),
                                           corner=getattr(self.cfg, "disclosure_corner", "top-right"))
            self.sync.observe_video(capture_ts)
            self.sync.extra_s = self.cfg.extra_video_delay_ms / 1000.0
            if self.cfg.av_sync:
                self._buffer.push(capture_ts, out)
                send = self._buffer.pop(time.perf_counter(), self.sync.pop_delay_s)
            else:
                send = out
            if send is not None and self._vcam is not None and self._vcam.running:
                self._vcam.send(send)
            rec = self.recorder
            if rec is not None:
                rec.push(send if send is not None else out)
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
                self.stats.status = "Running - connecting"
            else:
                self.stats.status = "Running"
            n_fps += 1
            if t3 - t_fps >= 1.0:
                self.stats.fps = n_fps / (t3 - t_fps)
                t_fps, n_fps = t3, 0

            spare = budget - (time.perf_counter() - t0)
            if spare > 0:
                self._stop.wait(spare)

    # ----- hold + reconnect: the real face is never shown -----
    def _hold(self, failed: str, notice: str, text: str = "Reconnecting..."):
        """Show the last swapped picture (dimmed) with a message, and reconnect in the background."""
        self._held = failed
        self._engine_name = "hold"
        self.stats.engine = "hold"
        self.stats.notice = notice
        if failed == "full_look":
            text = text.replace("Face Swap", "Full Look")
            notice = notice.replace("Face Swap", "Full Look")
            self.stats.notice = notice
        eng = HoldEngine(self._last_good, text)
        threading.Thread(target=self._reconnect, args=(failed,), daemon=True, name="full-look-reconnect").start()
        return eng

    def _reconnect(self, name: str) -> None:
        delay = 2.0
        while not self._stop.is_set() and self._held == name:
            try:
                eng = create_engine(name)
                eng.load_reference(self._ref, self._ref_lm)
                if self._stop.is_set():
                    eng.close()
                    return
                self._swap_in = eng
                return
            except Exception as e:
                log.info("Face Swap reconnect failed: %s", e)
                self._stop.wait(delay)
                delay = min(delay * 1.5, 10.0)

    def _use_reconnected(self) -> None:
        eng, self._swap_in = self._swap_in, None
        if eng is None:
            return
        old = self._engine
        self._engine = eng
        self._engine_name = self._held or eng.name
        self._held = None
        self.stats.engine = self._engine_name
        what = "Full Look" if self._engine_name == "full_look" else "Face Swap"
        self.stats.notice = f"{what} is back. Your call continues."
        if old is not None and hasattr(old, "close"):
            try:
                old.close()
            except Exception:
                pass
        self._setup_body()

    def _setup_body(self) -> None:
        """Nothing to do: Full Look redraws the whole person itself (Face Swap's skin match was removed)."""
        return

    def _style_body(self, twin, rgb, lm):
        return twin

    def _put_background(self, twin):
        """Your background picture behind you (on this laptop, both looks). Done once per new picture."""
        if not self._backdrop.has_image:
            return twin
        if twin is not self._bg_in or self._bg_out is None:
            self._bg_in = twin
            self._bg_out = self._backdrop.apply(twin)
        if self._backdrop.error:
            self.stats.notice = self._backdrop.error
        return self._bg_out

    def _fallback_render(self, err: Exception, lm, params):
        """The engine failed in the middle of a call: hold the last picture and reconnect."""
        log.warning("Engine %s failed: %s", self._engine_name, err)
        if self._engine_name == "hold":
            raise err
        old = self._engine
        if hasattr(old, "close"):
            try:
                old.close()
            except Exception:
                pass
        self._engine = self._hold(self._engine_name, "Full Look connection lost - reconnecting. "
                                  "Your real face is never shown.")
        return self._engine.render(lm, params)
