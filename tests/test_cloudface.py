"""Cloud Face end to end: access codes, server, desktop engine, live call, safety net."""
import asyncio
import socket
import threading
import time

import cv2
import numpy as np
import pytest
from aiohttp import web

from cloudface import codes
from cloudface.renderers import StubRenderer
from cloudface.server import CloudFace, build_app
from mirrorcall import cloud, tracking, upgrades
from mirrorcall.engines import EngineParams, EngineUnavailable
from mirrorcall.engines.cloud_face import CloudFaceEngine

SECRET = "seller-secret-0123456789abcdef"


class LiveServer:
    """A real Cloud Face server in a background thread (stand-in renderer, no GPU)."""

    def __init__(self, tmp_path, max_sessions=2, renderer=None):
        s = socket.socket(); s.bind(("127.0.0.1", 0)); self.port = s.getsockname()[1]; s.close()
        self.url = f"http://127.0.0.1:{self.port}"
        self.cf = CloudFace(SECRET, renderer or StubRenderer(), max_sessions=max_sessions,
                            usage_path=tmp_path / "usage.json")
        self.loop = asyncio.new_event_loop()
        self.started = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()
        self.started.wait(10)

    def _run(self):
        asyncio.set_event_loop(self.loop)
        self.runner = web.AppRunner(build_app(self.cf))
        self.loop.run_until_complete(self.runner.setup())
        self.loop.run_until_complete(web.TCPSite(self.runner, "127.0.0.1", self.port).start())
        self.started.set()
        self.loop.run_forever()

    def code(self, customer="Acme", hours=5.0, days=30):
        return codes.parse_code(codes.make_code(SECRET, self.url, customer, hours, days))

    def stop(self):
        fut = asyncio.run_coroutine_threadsafe(self.runner.cleanup(), self.loop)
        fut.result(10)
        self.loop.call_soon_threadsafe(self.loop.stop)


@pytest.fixture
def server(tmp_path):
    s = LiveServer(tmp_path)
    yield s
    try:
        s.stop()
    except Exception:
        pass


# ---------- codes ----------
def test_access_codes():
    c = codes.make_code(SECRET, "https://gpu.example.com/", "Acme Ltd", 10, 30)
    p = codes.parse_code(c)
    assert p.server == "https://gpu.example.com" and p.customer == "Acme Ltd" and p.hours == 10
    assert codes.verify_token(SECRET, p.token)["c"] == "Acme Ltd"
    assert codes.verify_token("another-secret-0123456789", p.token) is None       # can't be faked
    head, srv, payload, sig = c.split(".")
    import base64, json
    forged = base64.urlsafe_b64encode(json.dumps({"c": "Acme Ltd", "h": 999, "e": p.expires}).encode()).decode().rstrip("=")
    assert codes.verify_token(SECRET, f"{forged}.{sig}") is None                  # hours can't be changed
    old = codes.parse_code(codes.make_code(SECRET, "https://x.example.com", "Old", 1, -1))
    assert old.expired and codes.verify_token(SECRET, old.token) is None
    for bad in ("", "hello", "MCF1.a.b", "MCF1.!!.??.##"):
        with pytest.raises(ValueError):
            codes.parse_code(bad)
    with pytest.raises(ValueError):
        codes.make_code(SECRET, "http://plain.example.com", "x", 1, 1)               # https only


def test_code_saved_encrypted(tmp_path, server):
    raw = codes.make_code(SECRET, server.url, "Acme", 2, 30)
    cloud.save_code(raw, root=tmp_path)
    assert raw.encode() not in (tmp_path / cloud.CODE_FILE).read_bytes()
    assert cloud.load_code(root=tmp_path).customer == "Acme"
    cloud.forget_code(root=tmp_path)
    assert cloud.load_code(root=tmp_path) is None
    with pytest.raises(ValueError, match="expired"):
        cloud.save_code(codes.make_code(SECRET, server.url, "Old", 1, -1), root=tmp_path)


# ---------- cropping maths ----------
def test_crop_and_paste_back_line_up(face):
    img, lm = face
    m = cloud.crop_matrix(lm, 512, **cloud.SOURCE_CROP)
    eyes = (lm[468, :2] + lm[473, :2]) / 2
    e = m[:, :2] @ eyes + m[:, 2]
    assert 180 < e[0] < 330 and 150 < e[1] < 300, e            # face centred in the crop
    crop512 = cloud.crop(img, m, 512)
    assert tracking.detect_once(crop512) is not None            # still a clear face
    pb = cloud.PasteBack(img, m, 384)
    back = pb.apply(cv2.resize(crop512, (384, 384), interpolation=cv2.INTER_AREA))
    assert np.abs(back.astype(int) - img.astype(int)).mean() < 2.0   # pasting the same face changes nothing


# ---------- live ----------
def _pipeline(face, tmp_path, monkeypatch, code):
    from mirrorcall.pipeline import Pipeline, PipelineConfig
    from test_pipeline_ui import FakeCamera
    monkeypatch.setattr(cloud, "load_code", lambda root=None: code)
    img, lm = face
    cfg = PipelineConfig(fps=20, virtual_camera=False, quality="medium")
    return Pipeline(cfg, img, lm, engine_name="cloud_face", source_factory=lambda: FakeCamera(img))


def test_live_call_through_cloud(face, tmp_path, monkeypatch, server):
    p = _pipeline(face, tmp_path, monkeypatch, server.code())
    p.start()
    time.sleep(4)
    s = p.stats
    eng = p._engine
    st = eng.stats if hasattr(eng, "stats") else {}
    out, _, _ = p.latest()
    p.stop()
    assert s.error is None, s.error
    assert s.engine == "cloud_face" and not s.notice, s.notice
    assert st["frames"] > 30, st                     # faces really came back from the server
    assert st["delay_ms"] < 300
    assert out is not None and out.shape == (720, 1280, 3) and s.fps > 12
    for _ in range(50):                              # the server notices the closed session
        if server.cf.sessions == 0:
            break
        time.sleep(0.1)
    assert server.cf.sessions == 0                   # session closed cleanly
    assert server.cf.usage.used_h("Acme") > 0        # time is counted for the customer


def test_wrong_code_uses_standard(face, tmp_path, monkeypatch, server):
    bad = codes.parse_code(codes.make_code("not-the-seller-secret-123", server.url, "Fake", 99, 30))
    p = _pipeline(face, tmp_path, monkeypatch, bad)
    p.start()
    time.sleep(2.5)
    s = p.stats
    p.stop()
    assert s.error is None and s.engine == "lite" and "not valid" in s.notice and s.fps > 10


def test_hours_used_up_refused(face, server):
    c = server.code("Spent", hours=0.5)
    server.cf.usage.add("Spent", 0.6 * 3600)
    eng = CloudFaceEngine(code=c)
    with pytest.raises(EngineUnavailable, match="used up"):
        eng.load_reference(*face)


def test_server_full_refused(face, tmp_path):
    s = LiveServer(tmp_path, max_sessions=1)
    try:
        a = CloudFaceEngine(code=s.code())
        a.load_reference(*face)
        b = CloudFaceEngine(code=s.code("Other"))
        with pytest.raises(EngineUnavailable, match="full"):
            b.load_reference(*face)
        a.close()
    finally:
        s.stop()


def test_cloud_drops_mid_call_switches_to_standard(face, tmp_path, monkeypatch):
    s = LiveServer(tmp_path)
    p = _pipeline(face, tmp_path, monkeypatch, s.code())
    p.start()
    time.sleep(2.5)
    assert p.stats.engine == "cloud_face"
    s.stop()                                          # GPU server dies / internet lost
    time.sleep(6)
    st = p.stats
    out, _, _ = p.latest()
    p.stop()
    assert st.error is None, st.error
    assert st.engine == "lite" and "switched to Standard" in st.notice
    assert out is not None and st.fps > 10            # the call kept going


def test_connection_test_passes_and_enables_cloud(server, monkeypatch):
    from mirrorcall.config import Settings
    monkeypatch.setattr(cloud, "load_code", lambda root=None: server.code())
    r = upgrades.test_cloud_face(seconds=3.0)
    assert r.ok, r.message
    assert r.fps >= 15 and "hours left" in r.message
    s = Settings()
    assert upgrades.best_engine(s, "") == "lite"          # not used before the test is saved
    upgrades.save_test(s, r, "")
    assert upgrades.best_engine(s, "") == "cloud_face"     # now used automatically


def test_connection_test_fails_cleanly_when_offline(monkeypatch):
    c = codes.parse_code(codes.make_code(SECRET, "http://127.0.0.1:9", "X", 1, 1))
    r = upgrades.test_cloud_face(code=c, seconds=1.0)
    assert not r.ok and "Can't reach" in r.message


# ---------- the Upgrades page: paste code -> tested -> switched on ----------
def _wait(page, app):
    for _ in range(400):
        app.processEvents()
        if page._testing is None:
            return
        time.sleep(0.05)


def test_page_activate_code_end_to_end(server, monkeypatch, tmp_path):
    from PySide6.QtWidgets import QApplication
    from mirrorcall.ui.state import AppState
    from mirrorcall.ui.upgradespage import UpgradesPage
    app = QApplication.instance() or QApplication([])
    real = upgrades.test_cloud_face
    monkeypatch.setattr(upgrades, "test_cloud_face", lambda **k: real(code=cloud.load_code(), seconds=2.0))
    cloud.forget_code()
    st = AppState()
    st._gpus = []
    page = UpgradesPage(st, lambda: None)
    page.show()
    assert page.code_row.isVisible() and page.cloud["cloud_face"][1].isVisible()
    page.code_edit.setText("not a code")
    page.activate_btn.click()
    assert "not a MirrorCall Cloud Face code" in page.cloud_lbl.text()
    page.code_edit.setText(codes.make_code(SECRET, server.url, "Acme Ltd", 10, 30))
    page.activate_btn.click()
    _wait(page, app)
    assert "Cloud Face is active for Acme Ltd" in page.cloud_lbl.text(), page.cloud_lbl.text()
    assert not page.code_row.isVisible() and page.face_actions.isVisible()
    assert st.chosen_engine() == "cloud_face"
    page.face_remove_btn.click()
    assert cloud.load_code() is None and st.chosen_engine() == "lite"
    assert page.code_row.isVisible()
    page.close()
    cloud.forget_code()


def test_roundtrip_tool_measures_real_video_round_trip(server, tmp_path):
    """Phase A laptop test: real face frames go to the server and come back, timed."""
    from cloudface import roundtrip
    from mirrorcall.benchmark import driver_frames, sample_face
    img = sample_face()
    folder = tmp_path / "in"
    folder.mkdir()
    cv2.imwrite(str(folder / "me.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    w = None
    for f in driver_frames(img, 20):
        b = cv2.cvtColor(f, cv2.COLOR_RGB2BGR)
        if w is None:
            w = cv2.VideoWriter(str(folder / "talk.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (b.shape[1], b.shape[0]))
        w.write(b)
    w.release()
    r = roundtrip.run(server.code(), str(folder))
    c = r["clips"]["talk.mp4"]
    assert c["sent"] > 10 and c["faces_back"] >= c["sent"] - 2
    assert 0 < c["round_trip_ms_typical"] < 1000
    assert "round trip" in (folder / "roundtrip_report.txt").read_text()


def test_two_customers_never_see_each_others_face(tmp_path):
    """Two calls on one GPU server at the same time: each must get back only their own photo."""
    srv = LiveServer(tmp_path, max_sessions=2)
    clients = []
    try:
        a_img = np.full((512, 512, 3), (200, 40, 40), np.uint8)     # customer A: red photo
        b_img = np.full((512, 512, 3), (40, 40, 200), np.uint8)     # customer B: blue photo
        drv = np.full((256, 256, 3), 255, np.uint8)
        for img in (a_img, b_img):
            code = srv.code()
            c = cloud.CloudClient(code.server, code.token)
            assert c.ready.wait(10) and not c.dead
            c.send_source(img)
            assert c.source_ok.wait(10)
            clients.append(c)
        for _ in range(20):
            for c in clients:
                c.send_frame(drv)
            time.sleep(0.05)
        time.sleep(0.5)
        a_out, b_out = clients[0].latest()[1], clients[1].latest()[1]
        assert a_out[..., 0].mean() > a_out[..., 2].mean() + 50, "A must see A's (red) face"
        assert b_out[..., 2].mean() > b_out[..., 0].mean() + 50, "B must see B's (blue) face"
    finally:
        for c in clients:
            c.close()
        srv.stop()
