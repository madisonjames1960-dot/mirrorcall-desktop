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
    # and it carries the chosen face (the stand-in stamps it on the nose point the app sent)
    from mirrorcall.faceswap import five_points
    cx, cy = (five_points(face[1])[2] * k).astype(int)
    patch = last[cy - 32:cy + 32, cx - 32:cx + 32].astype(int)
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


# ---------- the REAL swap through the real cloud server (runs where the model files are present) ----------
import os
from pathlib import Path

REAL_MODELS = Path(os.environ.get("MIRRORCALL_TEST_MODELS", "/home/claude/models"))
HOPPER = Path(cv2.__file__).parents[1] / "matplotlib" / "mpl-data" / "sample_data" / "grace_hopper.jpg"


@pytest.mark.skipif(not (REAL_MODELS / "inswapper_128.onnx").exists(), reason="swap model files not here")
def test_real_face_swap_through_cloud_server(face, tmp_path, monkeypatch):
    """App engine -> cloud server -> real inswapper (CPU here, GPU on the rented server) -> back to the app.
    Fast quality here: High quality takes ~6 s per picture on this test machine's plain processor."""
    from mirrorcall import faceswap as _fs
    monkeypatch.setattr(_fs, "user_options", lambda: {"high": False, "keep_mouth": False})
    from cloudface.renderers import SwapRenderer
    from mirrorcall import faceswap, tracking
    from mirrorcall.engines import EngineParams
    rend = SwapRenderer(models_dir=str(REAL_MODELS))
    s = LiveServer(tmp_path, renderer=StubRenderer(), swap_renderer=rend)
    try:
        cam = cv2.cvtColor(cv2.imread(str(HOPPER)), cv2.COLOR_BGR2RGB)     # "the webcam": a different person
        lt = tracking.detect_once(cam)
        eng = CloudSwapEngine(code=s.code())
        eng.load_reference(*face)                                          # the chosen face
        t0 = time.time()
        out = None
        while time.time() - t0 < 30:
            eng.feed_camera(cam, lt)
            out = eng.render(lt, EngineParams())
            if eng.stats["frames"] >= 2:
                break
            time.sleep(0.3)
        got = eng.stats["frames"]
        eng.close()
        assert got >= 2, "no swapped picture came back"
        assert out.shape == cam.shape                                      # whole picture, body kept
        x0, y0 = lt[:, :2].min(0).astype(int)
        x1, y1 = lt[:, :2].max(0).astype(int)
        diff = np.abs(out.astype(int) - cam.astype(int)).mean(axis=2)
        assert diff[y0:y1, x0:x1].mean() > 6                               # the face was really swapped
        keep = np.ones_like(diff, bool)
        keep[max(0, y0 - 40):y1 + 40, max(0, x0 - 40):x1 + 40] = False
        assert diff[keep].mean() < 3                                       # body and background stay (JPEG only)
        # same result as the laptop swap code
        sw = rend.sw                                                       # same loaded models, called directly
        sw.set_source(*face)
        local = sw.swap_face(cam, lt)
        assert np.abs(out[y0:y1, x0:x1].astype(int) - local[y0:y1, x0:x1].astype(int)).mean() < 12
        cv2.imwrite(str(tmp_path / "cloud_swap.jpg"), cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
        cv2.imwrite("/home/claude/calltest/cloud_swap_real_result.jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
    finally:
        s.stop()


@pytest.mark.skipif(not (REAL_MODELS / "gfpgan_1.4.onnx").exists(), reason="sharpener model not here")
def test_high_quality_is_sharper_and_options_reach_cloud(face, tmp_path):
    """High quality (4x detail + GFPGAN sharpener) gives a sharper face than the basic swap;
    the user's choices travel from the app to the cloud server."""
    from cloudface.renderers import SwapRenderer
    from mirrorcall import faceswap, tracking
    cam = cv2.cvtColor(cv2.imread(str(HOPPER)), cv2.COLOR_BGR2RGB)
    lt = tracking.detect_once(cam)
    r = SwapRenderer(models_dir=str(REAL_MODELS))                      # one copy of the models for the whole test
    sw = r.sw
    sw.set_source(*face)
    sw.set_quality(high=False, color=False)
    basic = sw.swap_face(cam, lt)
    sw.set_quality(high=True, color=True)
    assert sw.sharpener_on
    high = sw.swap_face(cam, lt)
    x0, y0 = lt[:, :2].min(0).astype(int)
    x1, y1 = lt[:, :2].max(0).astype(int)

    def sharp(img):
        g = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
        return cv2.Laplacian(g, cv2.CV_64F).var()
    assert sharp(high) > 1.3 * sharp(basic), (sharp(high), sharp(basic))
    # body and background still untouched
    keep = np.ones(cam.shape[:2], bool)
    keep[max(0, y0 - 60):y1 + 60, max(0, x0 - 60):x1 + 60] = False
    assert np.abs(high.astype(int) - cam.astype(int)).mean(axis=2)[keep].mean() < 0.5
    # real mouth option: the mouth area stays the webcam's
    sw.set_quality(keep_mouth=True)
    mouth = sw.swap_face(cam, lt)
    k = faceswap.five_points(lt)
    mx, my = ((k[3] + k[4]) / 2).astype(int)
    a = np.abs(mouth[my - 4:my + 4, mx - 10:mx + 10].astype(int) - cam[my - 4:my + 4, mx - 10:mx + 10].astype(int)).mean()
    b = np.abs(high[my - 4:my + 4, mx - 10:mx + 10].astype(int) - cam[my - 4:my + 4, mx - 10:mx + 10].astype(int)).mean()
    assert a < 0.4 * b, (a, b)
    # options reach the server's renderer
    seen = []
    assert "GFPGAN" in r.name
    real_render = r.render
    r.render = lambda *a, **kw: (seen.append(kw), real_render(*a, **kw))[1]
    s = LiveServer(tmp_path, renderer=StubRenderer(), swap_renderer=r)
    try:
        c = cloud.CloudClient(s.url, s.code().token, mode="swap", options={"high": False, "keep_mouth": True})
        from cloudface.protocol import pack_kps
        assert c.ready.wait(10)
        c.send_source(face[0], prefix=pack_kps(faceswap.five_points(face[1])))
        assert c.source_ok.wait(20)
        c.send_frame(cam, prefix=pack_kps(faceswap.five_points(lt)))
        t0 = time.time()
        while not seen and time.time() - t0 < 20:
            time.sleep(0.2)
        c.close()
        assert seen and seen[0] == {"high": False, "keep_mouth": True}
    finally:
        s.stop()


class SlowHighStub(StubSwapRenderer):
    """A server where High quality is too slow (like a weak GPU) but Fast is fine."""
    def render(self, frame_rgb, reset=False, kps=None, high=True, keep_mouth=False):
        if high:
            time.sleep(0.25)                                # ~4 pictures/s: too slow for a call
        return super().render(frame_rgb, reset, kps)


def test_too_slow_high_quality_switches_to_fast(monkeypatch, tmp_path):
    from mirrorcall import faceswap as _fs
    s = LiveServer(tmp_path, renderer=StubRenderer(), swap_renderer=SlowHighStub())
    try:
        monkeypatch.setattr(cloud, "load_code", lambda root=None: s.code())
        monkeypatch.setattr(_fs, "user_options", lambda: {"high": True, "keep_mouth": False})
        r = upgrades.test_cloud("swap", seconds=3.0)
        assert r.ok and r.switched_to_fast and "Fast quality is used" in r.message, r.message
    finally:
        s.stop()
