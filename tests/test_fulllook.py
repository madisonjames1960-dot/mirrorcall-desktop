"""Full Look (Decart): the photo takes over the whole look. Tested with a stand-in for Decart's servers
(this test machine cannot reach Decart). The real check is the 'Test Full Look' button on the laptop."""
import asyncio
import base64
import json
import socket
import threading
import time

import cv2
import numpy as np
import pytest

from mirrorcall import upgrades
from mirrorcall.engines import full_look
from mirrorcall.engines.base import EngineUnavailable
from mirrorcall.engines.full_look import DecartBackend, FullLookEngine


# ---------- a stand-in for Decart: redraws each picture "as the reference person" ----------
class FakeDecart:
    instances = []
    fail_key = "bad-key-123456"
    fps = 25
    alive = True                       # set False to simulate Decart / the internet dropping

    def __init__(self, api_key, ref_jpeg, on_frame, on_tick, on_state, on_error):
        self.key, self.ref = api_key, ref_jpeg
        self.on_frame, self.on_tick, self.on_state, self.on_error = on_frame, on_tick, on_state, on_error
        self.latest = None
        self.received = 0
        self._stop = threading.Event()
        ref = cv2.imdecode(np.frombuffer(ref_jpeg, np.uint8), cv2.IMREAD_COLOR)
        self.ref_small = cv2.cvtColor(cv2.resize(ref, (160, 160)), cv2.COLOR_BGR2RGB)
        FakeDecart.instances.append(self)

    def start(self, timeout):
        if self.key == self.fail_key:
            raise EngineUnavailable("Decart did not accept this API key. Check it at platform.decart.ai.")
        if not FakeDecart.alive:
            raise EngineUnavailable("Full Look could not connect: no internet")
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        t, sec = time.time(), 0
        while not self._stop.is_set():
            if not FakeDecart.alive:
                self.on_state("disconnected")
                return
            if self.latest is not None:
                out = (self.latest.astype(np.float32) * 0.6 + np.array([90, 20, 120]) * 0.4).astype(np.uint8)
                out[20:180, 20:180] = self.ref_small            # "the reference person"
                self.on_frame(out)
            if time.time() - t >= 1:
                sec += 1
                t = time.time()
                self.on_tick(sec)
            time.sleep(1 / self.fps)

    def send(self, rgb):
        self.latest = rgb
        self.received += 1

    def close(self):
        self._stop.set()


@pytest.fixture(autouse=True)
def _fresh(monkeypatch, tmp_path):
    FakeDecart.instances.clear()
    FakeDecart.alive = True
    FakeDecart.fps = 25
    monkeypatch.setattr(full_look, "DecartBackend", FakeDecart)
    monkeypatch.setenv("DECART_API_KEY", "test-key-1234567890")
    yield


def _face():
    from mirrorcall.benchmark import sample_face
    from mirrorcall import tracking
    img = sample_face()
    return img, tracking.detect_once(img)


# ---------- pieces ----------
def test_key_is_kept_on_this_computer(tmp_path, monkeypatch):
    monkeypatch.delenv("DECART_API_KEY", raising=False)
    assert full_look.load_key(tmp_path) is None
    with pytest.raises(ValueError):
        full_look.save_key("short", tmp_path)
    full_look.save_key("  dk_live_abcdefghijklmnop  ", tmp_path)
    assert full_look.load_key(tmp_path) == "dk_live_abcdefghijklmnop"
    full_look.forget_key(tmp_path)
    assert full_look.load_key(tmp_path) is None


def test_reference_photo_is_head_and_shoulders_and_big_enough():
    img, lm = _face()
    jpg = full_look.reference_jpeg(img, lm)
    ref = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
    assert min(ref.shape[:2]) >= 512                      # Decart: at least 512x512
    assert abs(ref.shape[0] - ref.shape[1]) < ref.shape[0] * 0.3
    small = full_look.fit_16x9(np.zeros((480, 640, 3), np.uint8))
    assert small.shape == (720, 1280, 3)


# ---------- live call ----------
def _pipeline(img, lm, engine="full_look"):
    from mirrorcall.pipeline import Pipeline, PipelineConfig
    from test_pipeline_ui import FakeCamera
    cfg = PipelineConfig(fps=20, virtual_camera=False, quality="medium")
    cfg.swap_only = True
    cfg.skin_match = True
    return Pipeline(cfg, img, lm, engine_name=engine, source_factory=lambda: FakeCamera(img))


def test_full_look_live_call():
    img, lm = _face()
    p = _pipeline(img, lm)
    p.start()
    time.sleep(4)
    st = p.stats
    out, _, _ = p.latest()
    eng = p._engine
    estats = dict(eng.stats)
    body = p._body
    p.stop()
    assert st.error is None and st.engine == "full_look", (st.error, st.notice)
    assert estats["frames"] > 20 and estats["sent"] > 20 and estats["billed_s"] >= 2
    assert body is None                                   # no skin step: Decart redraws the whole person
    fake = FakeDecart.instances[0]
    assert fake.key == "test-key-1234567890"
    sent = fake.latest
    assert sent.shape == (720, 1280, 3)                   # webcam sent at Decart's size
    assert out is not None and st.fps > 10


def test_bad_key_shows_connecting_card_never_the_real_face(monkeypatch):
    monkeypatch.setenv("DECART_API_KEY", FakeDecart.fail_key)
    img, lm = _face()
    p = _pipeline(img, lm)
    p.start()
    time.sleep(2.5)
    st = p.stats
    out, _, _ = p.latest()
    p.stop()
    assert st.error is None and st.engine == "hold" and "API key" in st.notice
    assert out is not None and out.mean() < 60


def test_drop_then_comes_back():
    img, lm = _face()
    p = _pipeline(img, lm)
    p.start()
    time.sleep(3)
    assert p.stats.engine == "full_look"
    FakeDecart.alive = False                              # Decart / internet gone
    time.sleep(9)
    st = p.stats
    assert st.error is None and st.engine == "hold" and "Full Look" in st.notice, st.notice
    FakeDecart.alive = True
    t0 = time.time()
    while p.stats.engine != "full_look" and time.time() - t0 < 25:
        time.sleep(0.5)
    st = p.stats
    p.stop()
    assert st.engine == "full_look" and "back" in st.notice


# ---------- connection test (the button) ----------
def test_full_look_test_button_logic():
    res, pic = upgrades.test_full_look(seconds=2.0)
    assert res.ok and res.engine == "full_look" and "Works" in res.message, res.message
    assert pic is not None and pic.shape == (720, 1280, 3)
    FakeDecart.fps = 5
    res, _ = upgrades.test_full_look(seconds=2.0)
    assert not res.ok and "Too slow" in res.message
    res, pic = upgrades.test_full_look(key=FakeDecart.fail_key, seconds=1.0)
    assert not res.ok and "API key" in res.message and pic is None


def test_choice_in_settings_and_page(monkeypatch, tmp_path):
    from PySide6.QtWidgets import QApplication
    from mirrorcall.ui.state import AppState
    from mirrorcall.ui.upgradespage import UpgradesPage
    from mirrorcall import cloud
    app = QApplication.instance() or QApplication([])
    monkeypatch.delenv("DECART_API_KEY", raising=False)
    monkeypatch.setattr(full_look, "key_path", lambda root=None: tmp_path / "decart_key.txt")
    cloud.forget_code()
    st = AppState()
    st._gpus = []
    st.settings.face_swap_only = True
    st.settings.look_mode = "swap"
    (st.settings.extra or {}).pop("engine_tests", None)
    page = UpgradesPage(st, lambda: None)
    page.show()
    try:
        assert page.full_lbl.text() == "No Decart key yet." and not page.look_box.model().item(1).isEnabled()
        page.decart_edit.setText("dk_test_abcdefghijklmnop")
        page.decart_save.click()                       # saves the key and runs the test
        t0 = time.time()
        while page._full_testing is not None and time.time() - t0 < 30:
            app.processEvents()
            time.sleep(0.05)
        app.processEvents()
        assert "Works" in page.full_lbl.text(), page.full_lbl.text()
        assert full_look.load_key() == "dk_test_abcdefghijklmnop"
        assert page.decart_edit.text() == ""           # the key is not left on screen
        assert st.settings.look_mode == "full" and st.chosen_engine() == "full_look"
        page.look_box.setCurrentIndex(0)
        assert st.settings.look_mode == "swap" and st.chosen_engine() != "full_look"
        page.decart_forget.click()
        assert full_look.load_key() is None and not page.look_box.model().item(1).isEnabled()
    finally:
        page.close()
        (st.settings.extra or {}).pop("engine_tests", None)
        st.settings.look_mode = "swap"
        st.settings.save()


# ---------- Decart's real connector (kept in the app) against a stand-in signalling server ----------
class SignalServer:
    """Speaks Decart's first steps: livekit_join -> room info, set_image -> ack. Records what arrives."""

    def __init__(self, reject_key=False):
        from aiohttp import web
        s = socket.socket(); s.bind(("127.0.0.1", 0)); self.port = s.getsockname()[1]; s.close()
        self.seen, self.query = [], None
        self.reject = reject_key
        self.loop = asyncio.new_event_loop()
        app = web.Application()
        app.router.add_get("/v1/stream", self.handle)
        self.runner = web.AppRunner(app)

        def run():
            asyncio.set_event_loop(self.loop)
            self.loop.run_until_complete(self.runner.setup())
            self.loop.run_until_complete(web.TCPSite(self.runner, "127.0.0.1", self.port).start())
            self.loop.run_forever()
        threading.Thread(target=run, daemon=True).start()
        time.sleep(0.5)

    async def handle(self, request):
        from aiohttp import web
        self.query = dict(request.query)
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        if self.reject:
            await ws.send_str(json.dumps({"type": "error", "error": "Invalid API key"}))
        async for msg in ws:
            m = json.loads(msg.data)
            self.seen.append(m)
            if m.get("type") == "livekit_join":
                await ws.send_str(json.dumps({"type": "livekit_room_info", "livekit_url": "ws://127.0.0.1:9",
                                              "token": "t", "room_name": "r", "session_id": "s"}))
            elif m.get("type") == "set_image":
                await ws.send_str(json.dumps({"type": "set_image_ack", "success": True}))
        return ws

    def stop(self):
        self.loop.call_soon_threadsafe(self.loop.stop)


def _backend(url, key, ref):
    errs = []
    b = DecartBackend(key, ref, lambda f: None, lambda s: None, lambda s: None, errs.append, base_url=url)
    return b, errs


def test_real_connector_sends_photo_and_prompt_to_decart():
    srv = SignalServer()
    img, lm = _face()
    ref = full_look.reference_jpeg(img, lm)
    b, _ = _backend(f"ws://127.0.0.1:{srv.port}", "dk_test_abcdefghijklmnop", ref)
    try:
        with pytest.raises(EngineUnavailable):          # no video server here - it stops after the handshake
            b.start(timeout=25)
        assert srv.query["api_key"] == "dk_test_abcdefghijklmnop" and srv.query["model"] == "lucy-2.1"
        kinds = [m.get("type") for m in srv.seen]
        assert "livekit_join" in kinds and "set_image" in kinds
        msg = next(m for m in srv.seen if m.get("type") == "set_image")
        assert msg.get("prompt") == full_look.PROMPT
        assert base64.b64decode(msg["image_data"]) == ref   # exactly the reference photo
    finally:
        b.close()
        srv.stop()


def test_real_connector_reports_a_bad_key_simply():
    srv = SignalServer(reject_key=True)
    img, lm = _face()
    b, _ = _backend(f"ws://127.0.0.1:{srv.port}", "dk_wrong_abcdefghijklmnop", full_look.reference_jpeg(img, lm))
    try:
        with pytest.raises(EngineUnavailable, match="API key"):
            b.start(timeout=25)
    finally:
        b.close()
        srv.stop()
