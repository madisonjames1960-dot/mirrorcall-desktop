"""End-to-end pipeline with a fake camera, memory stability, and UI start-up."""
import gc
import math
import time

import cv2
import numpy as np
import psutil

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


def _run(face, seconds, **kw):
    img, lm = face
    cfg = PipelineConfig(fps=20, virtual_camera=False, quality="medium")
    p = Pipeline(cfg, img, lm, source_factory=lambda: FakeCamera(img, **kw))
    p.start()
    time.sleep(seconds)
    return p


def test_pipeline_end_to_end(face):
    p = _run(face, 3.0)
    out, cam, lm = p.latest()
    s = p.stats
    p.stop()
    assert s.error is None, s.error
    assert s.calibrated and s.face_found
    assert out.shape == (720, 1280, 3)
    assert s.fps > 10, s.fps


def test_pipeline_survives_face_loss(face):
    p = _run(face, 3.0, blank_between=(15, 40))
    s = p.stats
    out, _, _ = p.latest()
    p.stop()
    assert s.error is None and out is not None and s.face_found


def test_pipeline_memory_is_stable(face):
    img, lm = face
    proc = psutil.Process()
    p = _run(face, 2.0)
    gc.collect()
    m1 = proc.memory_info().rss
    time.sleep(6.0)
    gc.collect()
    m2 = proc.memory_info().rss
    p.stop()
    assert (m2 - m1) / 2**20 < 40, f"memory grew {(m2 - m1) / 2**20:.1f} MB"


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
    from mirrorcall.ui.widgets import STYLE
    app = QApplication.instance() or QApplication([])
    app.setStyleSheet(STYLE)
    st = AppState()
    w = MainWindow(st)
    w.show()
    for i in range(4):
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


class BrightnessCamera(FakeCamera):
    """Sample face that gets darker half way (someone switches a light off)."""

    def read(self):
        ok, f = super().read()
        if self.i > 30:
            f = cv2.convertScaleAbs(f, alpha=0.6, beta=0)
        return ok, f


def test_pipeline_with_side_photos_and_room_light(face, turn_face):
    img, lm = face
    cfg = PipelineConfig(fps=20, virtual_camera=False, quality="medium", match_light=True)
    p = Pipeline(cfg, img, lm, side_views=[turn_face(25), turn_face(-25)],
                 source_factory=lambda: BrightnessCamera(img))
    p.start()
    time.sleep(5.0)
    s = p.stats
    eng = p._engine
    gain = p.light_gain
    p.stop()
    assert s.error is None, s.error
    assert eng.view_count == 2
    assert gain < 0.92, f"twin should darken when the room gets darker (gain {gain:.2f})"
    assert gain >= 0.8


def test_room_light_can_be_turned_off(face):
    img, lm = face
    cfg = PipelineConfig(fps=20, virtual_camera=False, quality="medium", match_light=False)
    p = Pipeline(cfg, img, lm, source_factory=lambda: BrightnessCamera(img))
    p.start()
    time.sleep(3.5)
    gain = p.light_gain
    p.stop()
    assert gain == 1.0
