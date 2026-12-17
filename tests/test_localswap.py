"""Free Face Swap test on this laptop: maths, downloads, real model (when present), engine, page."""
import hashlib
import http.server
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from mirrorcall import faceswap, tracking, upgrades
from mirrorcall.config import Settings
from mirrorcall.engines.local_swap import LocalSwapEngine

REAL_MODELS = Path(os.environ.get("MIRRORCALL_TEST_MODELS", "/home/claude/models"))
HOPPER = Path(cv2.__file__).parents[1] / "matplotlib" / "mpl-data" / "sample_data" / "grace_hopper.jpg"
need_models = pytest.mark.skipif(not faceswap.models_ready(REAL_MODELS), reason="swap model files not here")


# ---------- face position maths ----------
def test_five_points_and_alignment(face):
    img, lm = face
    k = faceswap.five_points(lm)
    assert k[0, 0] < k[1, 0] and k[3, 0] < k[4, 0]            # image-left eye / mouth corner first
    assert k[0, 1] < k[2, 1] < k[3, 1]                        # eyes above nose above mouth
    m = faceswap.align_matrix(k, 112)
    mapped = k @ m[:, :2].T + m[:, 2]
    assert np.abs(mapped - faceswap.ARCFACE_DST).max() < 12    # lands on the template ArcFace expects


# ---------- downloads ----------
class _Files(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


@pytest.fixture
def file_server(tmp_path):
    src = tmp_path / "srv"
    src.mkdir()
    handler = lambda *a, **k: _Files(*a, directory=str(src), **k)
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield src, f"http://127.0.0.1:{httpd.server_address[1]}/"
    httpd.shutdown()


def test_download_checks_every_file(file_server, tmp_path, monkeypatch):
    src, url = file_server
    a, b = os.urandom(3000), os.urandom(5000)
    (src / "a.onnx").write_bytes(a)
    (src / "b.onnx").write_bytes(b)
    good = (faceswap.ModelFile("a.onnx", hashlib.sha256(a).hexdigest(), 3000),
            faceswap.ModelFile("b.onnx", hashlib.sha256(b).hexdigest(), 5000))
    monkeypatch.setattr(faceswap, "MODELS", good)
    dest = tmp_path / "models"
    dest.mkdir()
    seen = []
    faceswap.download_models(progress=seen.append, root=dest, base_url=url)
    assert faceswap.models_ready(dest) and seen[-1] == 1.0
    # a damaged file is refused and not kept
    (dest / "b.onnx").unlink()
    (src / "b.onnx").write_bytes(os.urandom(5000))
    with pytest.raises(IOError, match="did not download correctly"):
        faceswap.download_models(root=dest, base_url=url)
    assert not (dest / "b.onnx").exists() and not (dest / "b.part").exists()


# ---------- the real swap model (runs where the model files are present) ----------
@need_models
def test_real_swap_changes_only_the_face(face):
    src, ls = face
    tgt = cv2.cvtColor(cv2.imread(str(HOPPER)), cv2.COLOR_BGR2RGB)
    lt = tracking.detect_once(tgt)
    sw = faceswap.LocalSwapper(REAL_MODELS)
    sw.set_source(src, ls)
    out = sw.swap_face(tgt, lt)
    assert out.shape == tgt.shape and out.dtype == np.uint8
    x0, y0 = lt[:, :2].min(0).astype(int)
    x1, y1 = lt[:, :2].max(0).astype(int)
    diff = np.abs(out.astype(int) - tgt.astype(int)).mean(axis=2)
    assert diff[y0:y1, x0:x1].mean() > 6                     # the face really changed
    keep = np.ones_like(diff, bool)
    keep[max(0, y0 - 40):y1 + 40, max(0, x0 - 40):x1 + 40] = False
    assert diff[keep].mean() < 0.5                            # body, uniform, background untouched
    same = faceswap.LocalSwapper(REAL_MODELS)
    same.set_source(tgt, lt)
    back = same.swap_face(tgt, lt)
    assert np.abs(back.astype(int) - tgt.astype(int)).mean() < 5   # self-swap: placement is right


# ---------- the engine in a live session (fast stand-in swapper) ----------
class FakeSwapper:
    def __init__(self, *a, **k):
        self.src = None

    def set_source(self, rgb, lm):
        self.src = (255, 0, 255)

    def swap_face(self, rgb, lm):
        time.sleep(0.15)                                       # slow, like a laptop
        out = rgb.copy()
        x0, y0 = lm[:, :2].min(0).astype(int)
        x1, y1 = lm[:, :2].max(0).astype(int)
        out[y0:y1, x0:x1] = self.src
        return out


def test_live_session_with_laptop_test(face, monkeypatch):
    from mirrorcall.pipeline import Pipeline, PipelineConfig
    from test_pipeline_ui import FakeCamera
    monkeypatch.setattr(LocalSwapEngine, "availability", classmethod(lambda cls: None))
    import mirrorcall.engines as E
    monkeypatch.setitem(E.ENGINES, "local_swap", type("FastLocal", (LocalSwapEngine,), {
        "__init__": lambda self: LocalSwapEngine.__init__(self, FakeSwapper)}))
    img, lm = face
    p = Pipeline(PipelineConfig(fps=20, virtual_camera=False), img, lm,
                 engine_name="local_swap", source_factory=lambda: FakeCamera(img))
    p.start()
    first = None
    for _ in range(40):
        eng = p._engine
        if eng is not None and getattr(eng, "_last", None) is not None and first is None:
            first = eng._last.copy()
        time.sleep(0.05)
        if first is not None:
            break
    time.sleep(3)
    s = p.stats
    st = p._engine.stats
    last = p._engine._last.copy()
    p.stop()
    assert s.error is None and s.engine == "local_swap", (s.error, s.notice)
    assert first is not None and first.mean() < 40           # never the real face while preparing
    assert st["swaps"] >= 5 and 2 <= st["updates_per_s"] <= 8 # slow, honestly reported
    assert s.fps > 12                                         # the app itself stays smooth
    assert (last == (255, 0, 255)).all(axis=2).sum() > 1000   # swapped pictures are what is sent


def test_laptop_test_only_beats_the_cloud_when_switched_on(monkeypatch):
    from mirrorcall.engines.cloud_swap import CloudSwapEngine
    monkeypatch.setattr(LocalSwapEngine, "availability", classmethod(lambda cls: None))
    s = Settings()
    s.extra = {}
    assert upgrades.swap_engine(s) == "local_swap"         # nothing else set up: the laptop test
    monkeypatch.setattr(CloudSwapEngine, "availability", classmethod(lambda cls: None))
    s.extra = {"engine_tests": {"cloud_swap": {"engine": "cloud_swap", "ok": True, "fps": 20}}}
    assert upgrades.swap_engine(s) == "cloud_swap"         # the cloud wins once it passed its test
    s.local_swap_test = True
    assert upgrades.swap_engine(s) == "local_swap"         # unless the laptop test box is ticked


def test_missing_files_shows_connecting_not_real_face(face, tmp_path, monkeypatch):
    from mirrorcall.pipeline import Pipeline, PipelineConfig
    from test_pipeline_ui import FakeCamera
    monkeypatch.setattr(faceswap, "models_dir", lambda: tmp_path)
    img, lm = face
    p = Pipeline(PipelineConfig(fps=20, virtual_camera=False), img, lm,
                 engine_name="local_swap", source_factory=lambda: FakeCamera(img))
    p.start()
    time.sleep(2)
    s = p.stats
    p.stop()
    out, _, _ = p.latest()
    # Face Swap only: no Standard twin and never the real face - a dark "Connecting" card, retrying
    assert s.error is None and s.engine == "hold" and "Download the Face Swap test files" in s.notice
    assert out is not None and out.mean() < 60


# ---------- the Upgrades page ----------
def test_page_download_then_switch_on(monkeypatch, tmp_path):
    from PySide6.QtWidgets import QApplication
    from mirrorcall.ui.state import AppState
    from mirrorcall.ui.upgradespage import UpgradesPage
    app = QApplication.instance() or QApplication([])
    state = {"ready": False}
    monkeypatch.setattr(faceswap, "models_ready", lambda root=None, files=None: state["ready"])

    def fake_download(progress=None, **k):
        for f in (0.25, 0.5, 1.0):
            time.sleep(0.1)
            progress(f)
        state["ready"] = True
    monkeypatch.setattr(faceswap, "download_models", fake_download)
    from mirrorcall import cloud
    cloud.forget_code()
    st = AppState()
    (st.settings.extra or {}).pop("engine_tests", None)
    st._gpus = []
    page = UpgradesPage(st, lambda: None)
    page.show()
    try:
        assert page.local_dl_btn.isVisible() and not page.local_check.isVisible()
        assert "Personal use only" in page.local_lbl.text()
        page.local_dl_btn.click()
        for _ in range(100):
            app.processEvents()
            if not page.local_timer.isActive():
                break
            time.sleep(0.05)
        assert "Test files are ready" in page.local_lbl.text(), page.local_lbl.text()
        assert page.local_check.isVisible() and not page.local_dl_btn.isVisible()
        page.local_check.setChecked(True)
        assert st.settings.local_swap_test and st.chosen_engine() == "local_swap"
        page.local_check.setChecked(False)
        assert st.chosen_engine() == "local_swap"      # Face Swap only: the laptop until the cloud is set up
    finally:
        page.close()
