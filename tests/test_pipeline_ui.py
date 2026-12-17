"""End-to-end pipeline with a fake camera, memory stability, and UI start-up."""
import gc
import math
import time

import cv2
import numpy as np
import psutil
import pytest

from mirrorcall import engines
from mirrorcall.engines.base import TwinEngine
from mirrorcall.pipeline import Pipeline, PipelineConfig


class FakeCamera:
    """Plays the sample face with head motion; can 'lose' the face for a while."""

    def __init__(self, img, blank_between=None):
        self.bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        self.i = 0
        self.blank_between = blank_between

    def read(self):
        self.i += 1
        h, w = self.bgr.shape[:2]
        if self.blank_between and self.blank_between[0] <= self.i < self.blank_between[1]:
            return True, np.full_like(self.bgr, 40)
        m = cv2.getRotationMatrix2D((w / 2, h / 2), 8 * math.sin(self.i / 5), 1.0)
        return True, cv2.warpAffine(self.bgr, m, (w, h), borderMode=cv2.BORDER_REPLICATE)

    def release(self):
        pass


class TintSwap(TwinEngine):
    """Stand-in Face Swap engine: returns the webcam picture tinted blue (no model, no network)."""
    name = "tint_swap"
    title = "Tint swap (test)"
    wants_camera = True
    real_scene = True

    def __init__(self):
        self.frame = None

    def load_reference(self, rgb, landmarks):
        pass

    def set_neutral(self, driver_landmarks):
        pass

    def feed_camera(self, rgb, landmarks=None):
        self.frame = rgb

    def render(self, driver_landmarks, params):
        out = self.frame.copy()
        out[..., 2] = 255
        return out

    @property
    def ready(self):
        return self.frame is not None

    @property
    def calibrated(self):
        return True

    def close(self):
        pass


@pytest.fixture
def tint(monkeypatch):
    monkeypatch.setitem(engines.ENGINES, TintSwap.name, TintSwap)
    return TintSwap.name


def _run(face, seconds, engine="tint_swap", **kw):
    img, lm = face
    cfg = PipelineConfig(fps=20, virtual_camera=False)
    p = Pipeline(cfg, img, lm, engine_name=engine, source_factory=lambda: FakeCamera(img, **kw))
    p.start()
    time.sleep(seconds)
    return p


def test_pipeline_end_to_end(face, tint):
    p = _run(face, 3.0)
    out, cam, lm = p.latest()
    s = p.stats
    p.stop()
    assert s.error is None, s.error
    assert s.calibrated and s.face_found and s.engine == "tint_swap"
    assert out.shape == (720, 1280, 3)
    assert s.fps > 10, s.fps


def test_pipeline_survives_face_loss(face, tint):
    p = _run(face, 3.0, blank_between=(15, 40))
    s = p.stats
    out, _, _ = p.latest()
    p.stop()
    assert s.error is None and out is not None and s.face_found


def test_pipeline_memory_is_stable(face, tint):
    proc = psutil.Process()
    p = _run(face, 2.0)
    gc.collect()
    m1 = proc.memory_info().rss
    time.sleep(6.0)
    gc.collect()
    m2 = proc.memory_info().rss
    p.stop()
    assert (m2 - m1) / 2**20 < 40, f"memory grew {(m2 - m1) / 2**20:.1f} MB"


def test_no_look_set_up_never_shows_the_real_face(face):
    """Without an access code, Face Swap can't connect: the pipeline holds a 'Connecting' picture."""
    p = _run(face, 2.5, engine="cloud_swap")
    out, cam, _ = p.latest()
    s = p.stats
    p.stop()
    assert out is not None and not s.calibrated
    assert s.engine == "hold" and "onnect" in s.status + (s.notice or "")
    # the output is a dark hold picture, not the bright camera picture
    assert out.mean() < 60, out.mean()


def test_missing_camera_reports_error(face):
    img, lm = face
    p = Pipeline(PipelineConfig(virtual_camera=False), img, lm, source_factory=lambda: None)
    p.start()
    time.sleep(1.5)
    assert p.stats.status == "Error" and "Camera" in p.stats.error
    p.stop()


def test_ui_starts_and_pages_work(face, tmp_path):
    from PySide6.QtWidgets import QApplication
    from mirrorcall.ui.app import MainWindow
    from mirrorcall.ui.state import AppState
    from mirrorcall.ui.widgets import apply_theme
    app = QApplication.instance() or QApplication([])
    apply_theme(app)
    st = AppState()
    w = MainWindow(st)
    w.show()
    for i in range(w.nav.count()):
        w.nav.setCurrentRow(i)
        app.processEvents()
    # load a photo through the studio page like a user would
    path = tmp_path / "me.jpg"
    cv2.imwrite(str(path), cv2.cvtColor(face[0], cv2.COLOR_RGB2BGR))
    w.studio.load_photo(str(path))
    assert w.studio.photo_check.ok
    assert not w.studio.create_btn.isEnabled()        # consent + live check still missing
    w.studio.name_edit.setText("Test Person")
    w.studio.consent_box.setChecked(True)
    w.studio.live_passed = True
    w.studio.update_create_enabled()
    assert w.studio.create_btn.isEnabled()
    w.close()


def test_tag_corner_setting_moves_the_tag_in_a_running_session(face, tint):
    from PySide6.QtWidgets import QApplication
    from mirrorcall.ui.pages import SettingsPage
    from mirrorcall.ui.state import AppState
    app = QApplication.instance() or QApplication([])
    st = AppState()
    old = st.settings.disclosure_corner
    page = SettingsPage(st, lambda: None)
    p = _run(face, 1.5)
    st.pipeline = p
    seen = []
    real = p._compositor.compose
    p._compositor.compose = lambda *a, **k: (seen.append(k.get("corner")), real(*a, **k))[1]
    try:
        page.corner_box.setCurrentIndex(page.corner_box.findData("bottom-left"))
        app.processEvents()
        assert st.settings.disclosure_corner == "bottom-left" and p.cfg.disclosure_corner == "bottom-left"
        time.sleep(1.0)
        assert seen and seen[-1] == "bottom-left"            # the next pictures carry the tag bottom-left
    finally:
        st.pipeline = None
        p.stop()
        page.close()
        st.settings.disclosure_corner = old
        st.settings.save()
