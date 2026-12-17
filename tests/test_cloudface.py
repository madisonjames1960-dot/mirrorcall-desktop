"""Cloud Face Swap server: access codes, the server, connection limits, and the access code page."""
import asyncio
import socket
import threading
import time

import pytest
from aiohttp import web

from cloudface import codes
from cloudface.renderers import StubSwapRenderer
from cloudface.server import CloudFace, build_app
from mirrorcall import cloud, upgrades
from mirrorcall.engines import EngineUnavailable
from mirrorcall.engines.cloud_swap import CloudSwapEngine

SECRET = "seller-secret-0123456789abcdef"


class LiveServer:
    """A real cloud Face Swap server in a background thread (stand-in renderer, no GPU)."""

    def __init__(self, tmp_path, max_sessions=2, renderer=None, port=0):
        if port:
            self.port = port
        else:
            s = socket.socket(); s.bind(("127.0.0.1", 0)); self.port = s.getsockname()[1]; s.close()
        self.url = f"http://127.0.0.1:{self.port}"
        self.cf = CloudFace(SECRET, renderer or StubSwapRenderer(), max_sessions=max_sessions,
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


# ---------- the server offers Face Swap only ----------
def test_server_reports_face_swap_only(server):
    import json, urllib.request
    with urllib.request.urlopen(server.url + "/health", timeout=5) as r:
        h = json.loads(r.read())
    assert h["ok"] and h["modes"] == ["swap"]


def test_old_app_asking_for_twin_mode_is_told_to_update(server):
    c = cloud.CloudClient(server.url, server.code().token, mode="face")
    try:
        assert c.ready.wait(10)
        assert c.dead and "only offers Face Swap" in c.error, c.error
    finally:
        c.close()


def test_swap_models_that_fail_to_load_give_a_clear_message(tmp_path):
    s = LiveServer(tmp_path)
    s.cf._renderer = None                                   # as on a fresh server: load on first use

    def broken():
        raise RuntimeError("model file missing")
    import cloudface.server as srv
    old = srv.make_renderer
    srv.make_renderer = broken
    try:
        c = cloud.CloudClient(s.url, s.code().token)
        assert c.ready.wait(10)
        assert c.dead and "could not start Face Swap" in c.error, c.error
        c.close()
    finally:
        srv.make_renderer = old
        s.stop()


# ---------- limits ----------
def test_wrong_code_refused(face, server):
    bad = codes.parse_code(codes.make_code("not-the-seller-secret-123", server.url, "Fake", 99, 30))
    eng = CloudSwapEngine(code=bad)
    with pytest.raises(EngineUnavailable, match="not valid"):
        eng.load_reference(*face)


def test_hours_used_up_refused(face, server):
    c = server.code("Spent", hours=0.5)
    server.cf.usage.add("Spent", 0.6 * 3600)
    eng = CloudSwapEngine(code=c)
    with pytest.raises(EngineUnavailable, match="used up"):
        eng.load_reference(*face)


def test_server_full_refused(face, tmp_path):
    s = LiveServer(tmp_path, max_sessions=1)
    try:
        a = CloudSwapEngine(code=s.code())
        a.load_reference(*face)
        b = CloudSwapEngine(code=s.code("Other"))
        with pytest.raises(EngineUnavailable, match="full"):
            b.load_reference(*face)
        a.close()
    finally:
        s.stop()


def test_time_is_counted_and_session_closes(face, server):
    eng = CloudSwapEngine(code=server.code())
    eng.load_reference(*face)
    img = face[0]
    t0 = time.time()
    while time.time() - t0 < 2.5:
        eng.feed_camera(img, face[1])
        eng.render(face[1], None)
        time.sleep(0.05)
    assert eng.stats["frames"] > 10, eng.stats
    eng.close()
    for _ in range(50):
        if server.cf.sessions == 0:
            break
        time.sleep(0.1)
    assert server.cf.sessions == 0                   # session closed cleanly
    assert server.cf.usage.used_h("Acme") > 0        # time is counted for the customer


def test_connection_test_fails_cleanly_when_offline():
    c = codes.parse_code(codes.make_code(SECRET, "http://127.0.0.1:9", "X", 1, 1))
    r = upgrades.test_cloud(code=c, seconds=1.0)
    assert not r.ok and "Can't reach" in r.message


# ---------- the Upgrades page: paste code -> tested -> switched on ----------
def _wait(page, app):
    for _ in range(400):
        app.processEvents()
        if page._testing is None:
            return
        time.sleep(0.05)


def test_page_activate_code_end_to_end(server, monkeypatch):
    from PySide6.QtWidgets import QApplication
    from mirrorcall import faceswap as _fs
    from mirrorcall.ui.state import AppState
    from mirrorcall.ui.upgradespage import UpgradesPage
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(_fs, "models_ready", lambda root=None, files=None: False)   # no laptop Face Swap
    real = upgrades.test_cloud
    monkeypatch.setattr(upgrades, "test_cloud", lambda code=None, **k: real(code=cloud.load_code(), seconds=2.0))
    cloud.forget_code()
    st = AppState()
    st._gpus = []
    (st.settings.extra or {}).pop("engine_tests", None)
    page = UpgradesPage(st, lambda: None)
    page.show()
    try:
        assert page.code_row.isVisible() and st.chosen_engine() is None
        page.code_edit.setText("not a code")
        page.activate_btn.click()
        assert "not a MirrorCall" in page.cloud_lbl.text(), page.cloud_lbl.text()
        page.code_edit.setText(codes.make_code(SECRET, server.url, "Acme Ltd", 10, 30))
        page.activate_btn.click()
        _wait(page, app)
        assert "Acme Ltd" in page.cloud_lbl.text() and "active" in page.cloud_lbl.text(), page.cloud_lbl.text()
        assert not page.code_row.isVisible() and page.face_actions.isVisible()
        assert st.chosen_engine() == "cloud_swap"
        assert "Face Swap" in page.now_lbl.text(), page.now_lbl.text()
        page.face_remove_btn.click()
        assert cloud.load_code() is None and st.chosen_engine() is None
        assert page.code_row.isVisible()
    finally:
        page.close()
        (st.settings.extra or {}).pop("engine_tests", None)
        st.settings.save()
        cloud.forget_code()
