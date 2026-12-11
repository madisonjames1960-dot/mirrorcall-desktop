"""Face Swap mode end to end: server mode choice, desktop engine, live call, safety net, page."""
import time

import cv2
import numpy as np
import pytest

from cloudface.renderers import StubRenderer, StubSwapRenderer
from mirrorcall import cloud, upgrades
from mirrorcall.config import Settings
from mirrorcall.engines import EngineUnavailable
from mirrorcall.engines.cloud_swap import CloudSwapEngine
from test_cloudface import SECRET, LiveServer


@pytest.fixture
def swap_server(tmp_path):
    s = LiveServer(tmp_path, renderer=StubRenderer(), swap_renderer=StubSwapRenderer())
    yield s
    try:
        s.stop()
    except Exception:
        pass


def _pipeline(face, monkeypatch, code, camera=None):
    from mirrorcall.pipeline import Pipeline, PipelineConfig
    from test_pipeline_ui import FakeCamera
    monkeypatch.setattr(cloud, "load_code", lambda root=None: code)
    img, lm = face
    cfg = PipelineConfig(fps=20, virtual_camera=False, quality="medium")
    return Pipeline(cfg, img, lm, engine_name="cloud_swap", source_factory=camera or (lambda: FakeCamera(img)))


def test_live_call_in_face_swap_mode(face, monkeypatch, swap_server):
    p = _pipeline(face, monkeypatch, swap_server.code())
    p.start()
    time.sleep(4)
    s = p.stats
    eng = p._engine
    st = eng.stats
    last = eng._last.copy()
    out, _, _ = p.latest()
    p.stop()
    assert s.error is None, s.error
    assert s.engine == "cloud_swap" and not s.notice, s.notice
    assert st["frames"] > 30, st                         # swapped pictures really came back
    # the picture that came back is the whole webcam picture (its own shape, not a square face crop)
    img = face[0]
    k = 640 / img.shape[1] if img.shape[1] > 640 else 1.0
    assert last.shape[:2] == (int(img.shape[0] * k), int(img.shape[1] * k))
    # and it carries the chosen face (the stand-in stamps it in the middle)
    h, w = last.shape[:2]
    patch = last[h // 2 - 32:h // 2 + 32, w // 2 - 32:w // 2 + 32].astype(int)
    src = cv2.resize(cv2.resize(img, (int(img.shape[1] * min(1, 720 / max(img.shape[:2]))),
                                      int(img.shape[0] * min(1, 720 / max(img.shape[:2]))))), (64, 64),
                     interpolation=cv2.INTER_AREA).astype(int)
    assert np.abs(patch - src).mean() < 25
    assert out is not None and out.shape == (720, 1280, 3) and s.fps > 10


def test_real_face_never_shown_while_connecting(face, swap_server):
    eng = CloudSwapEngine(code=swap_server.code())
    eng.load_reference(*face)
    first = eng.render(None, None)                       # nothing back from the cloud yet
    eng.close()
    assert first.mean() < 40                              # dark "Connecting" card, not the webcam


def test_server_without_swap_mode_uses_standard(face, monkeypatch, tmp_path):
    s = LiveServer(tmp_path, renderer=StubRenderer(), modes=("face",))
    try:
        eng = CloudSwapEngine(code=s.code())
        with pytest.raises(EngineUnavailable, match="does not offer swap"):
            eng.load_reference(*face)
        p = _pipeline(face, monkeypatch, s.code())
        p.start()
        time.sleep(2.5)
        st = p.stats
        p.stop()
        assert st.error is None and st.engine == "lite" and "does not offer swap" in st.notice
    finally:
        s.stop()


def test_swap_cloud_drops_mid_call_switches_to_standard(face, monkeypatch, tmp_path):
    s = LiveServer(tmp_path, renderer=StubRenderer(), swap_renderer=StubSwapRenderer())
    p = _pipeline(face, monkeypatch, s.code())
    p.start()
    time.sleep(2.5)
    assert p.stats.engine == "cloud_swap"
    s.stop()
    time.sleep(6)
    st = p.stats
    out, _, _ = p.latest()
    p.stop()
    assert st.error is None, st.error
    assert st.engine == "lite" and "switched to Standard" in st.notice
    assert out is not None and st.fps > 10


def test_swap_connection_test_and_mode_choice(swap_server, monkeypatch):
    monkeypatch.setattr(cloud, "load_code", lambda root=None: swap_server.code())
    r = upgrades.test_cloud("swap", seconds=3.0)
    assert r.ok, r.message
    assert r.engine == "cloud_swap" and r.fps >= upgrades.SWAP_PASS_FPS
    rf = upgrades.test_cloud("face", seconds=2.0)
    s = Settings()
    upgrades.save_test(s, r, "")
    upgrades.save_test(s, rf, "")
    s.cloud_mode = "face"
    assert upgrades.best_engine(s, "") == "cloud_face"   # Face Swap is only used when chosen
    s.cloud_mode = "swap"
    assert upgrades.best_engine(s, "") == "cloud_swap"


def test_page_switch_to_face_swap(swap_server, monkeypatch):
    from PySide6.QtWidgets import QApplication
    from mirrorcall.ui.state import AppState
    from mirrorcall.ui.upgradespage import UpgradesPage
    from cloudface import codes
    app = QApplication.instance() or QApplication([])
    real = upgrades.test_cloud
    monkeypatch.setattr(upgrades, "test_cloud", lambda mode, **k: real(mode, code=cloud.load_code(), seconds=2.0))
    cloud.forget_code()
    st = AppState()
    st._gpus = []
    st.settings.cloud_mode = "face"
    page = UpgradesPage(st, lambda: None)
    page.show()
    try:
        assert not page.mode_row.isVisible()                 # no code yet: no mode choice
        page.code_edit.setText(codes.make_code(SECRET, swap_server.url, "Ilias", 5, 30))
        page.activate_btn.click()
        _wait(page, app)
        assert "Cloud Face is active" in page.cloud_lbl.text(), page.cloud_lbl.text()
        assert page.mode_row.isVisible()
        page.mode_box.setCurrentIndex(1)                      # choose Face Swap -> tested first
        _wait(page, app)
        assert "Face Swap is active" in page.cloud_lbl.text(), page.cloud_lbl.text()
        assert st.settings.cloud_mode == "swap" and st.chosen_engine() == "cloud_swap"
        page.mode_box.setCurrentIndex(0)                      # back to Twin: already tested, no new test
        assert st.chosen_engine() == "cloud_face"
    finally:
        page.close()
        cloud.forget_code()


def _wait(page, app):
    for _ in range(400):
        app.processEvents()
        if page._testing is None:
            return
        time.sleep(0.05)
