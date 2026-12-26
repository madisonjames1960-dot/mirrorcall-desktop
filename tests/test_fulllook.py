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

    def __init__(self, api_key, ref_jpeg, on_frame, on_tick, on_state, on_error, model=None):
        self.key, self.ref, self.model = api_key, ref_jpeg, model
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
    monkeypatch.setenv("MIRRORCALL_FULLLOOK_PLATFORM", "decart")       # tests below that use Xmax say so
    yield


def _face():
    from mirrorcall.samples import sample_face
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
    cfg = PipelineConfig(fps=20, virtual_camera=False)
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


def test_full_look_page_three_steps(monkeypatch, tmp_path):
    """Platform, key, Save and test: then Full Look is what calls use. No other look exists."""
    from PySide6.QtWidgets import QApplication
    from mirrorcall.ui.state import AppState
    from mirrorcall.ui.upgradespage import UpgradesPage
    app = QApplication.instance() or QApplication([])
    monkeypatch.delenv("DECART_API_KEY", raising=False)
    monkeypatch.setattr(full_look, "key_path", lambda root=None: tmp_path / "decart_key.txt")
    monkeypatch.setattr(full_look, "store_path", lambda root=None: tmp_path / "full_look.json")
    monkeypatch.setenv("MIRRORCALL_FULLLOOK_PLATFORM", "decart")
    st = AppState()
    (st.settings.extra or {}).pop("engine_tests", None)
    page = UpgradesPage(st, lambda: None)
    page.show()
    try:
        assert page.full_lbl.text() == "No Decart key yet." and st.chosen_engine() is None
        assert "platform.decart.ai" in page.platform_lbl.text()
        page.decart_edit.setText("dk_test_abcdefghijklmnop")
        page.decart_save.click()                       # saves the key and runs the test
        t0 = time.time()
        while page._full_testing is not None and time.time() - t0 < 60:
            app.processEvents()
            time.sleep(0.05)
        app.processEvents()
        assert "Works" in page.full_lbl.text(), page.full_lbl.text()
        assert "Ready" in page.look_why.text() and not page.look_why.isHidden()
        assert full_look.load_key() == "dk_test_abcdefghijklmnop"
        assert page.decart_edit.text() == ""           # the key is not left on screen
        assert st.chosen_engine() == "full_look"
        page.decart_forget.click()
        assert full_look.load_key() is None and st.chosen_engine() is None
        monkeypatch.delenv("MIRRORCALL_FULLLOOK_PLATFORM")
        assert [page.platform_box.itemText(i) for i in range(page.platform_box.count())] == ["MirrorCall minutes (your account)", "Xmax", "Decart"]
        page.platform_box.setCurrentIndex(page._platform_ids.index("xmax"))   # switch platform
        assert full_look.current_platform() == "xmax" and "platform.xmax.ai" in page.platform_lbl.text()
        assert page.full_lbl.text() == "No Xmax key yet."
        assert [page.model_box.itemData(i) for i in range(page.model_box.count())] == ["x2.2", "x2.2-flash"]
        page.platform_box.setCurrentIndex(page._platform_ids.index("decart"))
        assert page.model_box.currentData() == "lucy-2.6"                             # newest by default
    finally:
        page.close()
        (st.settings.extra or {}).pop("engine_tests", None)
        st.settings.save()


def test_session_without_a_passed_test_says_why(monkeypatch, tmp_path):
    from mirrorcall.ui.state import AppState
    monkeypatch.setattr(full_look, "store_path", lambda root=None: tmp_path / "full_look.json")
    st = AppState()
    (st.settings.extra or {}).pop("engine_tests", None)
    img, lm = _face()
    monkeypatch.setattr(st, "active_profile", lambda: ("p1", img, lm, {"name": "Me"}))
    msg = st.start_session()
    assert st.pipeline is None and msg.startswith("Full Look is not ready.") and "Save and test" in msg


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
        assert srv.query["api_key"] == "dk_test_abcdefghijklmnop" and srv.query["model"] == full_look.MODEL == "lucy-2.6"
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


def test_platforms_keep_their_own_keys(tmp_path, monkeypatch):
    monkeypatch.delenv("DECART_API_KEY", raising=False)
    monkeypatch.delenv("XMAX_API_KEY", raising=False)
    monkeypatch.delenv("MIRRORCALL_FULLLOOK_PLATFORM", raising=False)
    (tmp_path / "decart_key.txt").write_text("dk_old_abcdefghijklmnop")      # an older version's key
    assert full_look.current_platform(tmp_path) == "decart"                  # moved over, still used
    assert full_look.load_key(tmp_path) == "dk_old_abcdefghijklmnop"
    full_look.set_platform("xmax", tmp_path)
    assert full_look.load_key(tmp_path) is None
    full_look.save_key("xmax_key_abcdefghijklmnop", tmp_path)
    assert full_look.load_key(tmp_path) == "xmax_key_abcdefghijklmnop"
    assert full_look.load_key(tmp_path, platform="decart") == "dk_old_abcdefghijklmnop"
    full_look.forget_key(tmp_path)
    assert full_look.load_key(tmp_path) is None and full_look.load_key(tmp_path, platform="decart")
    assert list(full_look.PLATFORMS) == ["minutes", "xmax", "decart"]


def test_a_saved_fal_choice_falls_back_to_xmax(tmp_path, monkeypatch):
    """fal.ai was removed in 0.6.0: an older settings file that chose it now opens on Xmax."""
    import json
    monkeypatch.delenv("MIRRORCALL_FULLLOOK_PLATFORM", raising=False)
    (tmp_path / "full_look.json").write_text(json.dumps({"platform": "fal", "keys": {"fal": "k" * 20}}))
    assert full_look.current_platform(tmp_path) == "xmax"


# ---------- model choice ----------
def test_each_platform_keeps_its_own_model(tmp_path, monkeypatch):
    monkeypatch.delenv("MIRRORCALL_FULLLOOK_PLATFORM", raising=False)
    monkeypatch.delenv("MIRRORCALL_FULLLOOK_MODEL", raising=False)
    full_look.set_platform("decart", tmp_path)
    assert full_look.current_model(tmp_path) == "lucy-2.6"                      # newest by default
    full_look.set_model("lucy-2.5", tmp_path)
    assert full_look.current_model(tmp_path) == "lucy-2.5"
    with pytest.raises(ValueError):
        full_look.set_model("lucy-2-6", tmp_path)                               # fal's name, not Decart's
    with pytest.raises(ValueError):
        full_look.set_model("../../etc", tmp_path)
    full_look.set_platform("xmax", tmp_path)
    assert full_look.current_model(tmp_path) == "x2.2"
    full_look.set_platform("decart", tmp_path)
    assert full_look.current_model(tmp_path) == "lucy-2.5"                      # still remembered
    monkeypatch.setenv("MIRRORCALL_FULLLOOK_MODEL", "lucy-2.1")
    assert full_look.current_model(tmp_path) == "lucy-2.1"                      # override for testing


def test_chosen_model_reaches_the_platform(monkeypatch):
    monkeypatch.setenv("MIRRORCALL_FULLLOOK_MODEL", "lucy-2.5")
    img, lm = _face()
    eng = FullLookEngine()
    eng.load_reference(img, lm)
    try:
        assert FakeDecart.instances[-1].model == "lucy-2.5"
    finally:
        eng.close()


def test_changing_model_on_the_page_asks_for_a_new_test(monkeypatch, tmp_path):
    from PySide6.QtWidgets import QApplication
    from mirrorcall.ui.state import AppState
    from mirrorcall.ui.upgradespage import UpgradesPage
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(full_look, "key_path", lambda root=None: tmp_path / "decart_key.txt")
    monkeypatch.setattr(full_look, "store_path", lambda root=None: tmp_path / "full_look.json")
    monkeypatch.delenv("MIRRORCALL_FULLLOOK_PLATFORM", raising=False)
    full_look.set_platform("decart")
    st = AppState()
    res, _ = upgrades.test_full_look(seconds=1.5)
    assert res.ok, res.message
    upgrades.save_test(st.settings, res, "")
    page = UpgradesPage(st, lambda: None)
    page.show()
    try:
        assert st.chosen_engine() == "full_look"
        page.model_box.setCurrentIndex(page.model_box.findData("lucy-2.5"))
        app.processEvents()
        assert full_look.current_model() == "lucy-2.5"
        assert "full_look" not in upgrades.saved_tests(st.settings)          # must be tested again
        assert st.chosen_engine() is None
    finally:
        page.close()
        (st.settings.extra or {}).pop("engine_tests", None)
        st.settings.save()


def test_why_full_look_is_not_used_is_said_plainly(monkeypatch):
    """Full Look not ready: the reason is given in plain words."""
    from mirrorcall import upgrades
    from mirrorcall.config import Settings
    s = Settings()
    s.extra = {}
    assert "Not tested yet" in upgrades.full_look_problem(s)
    upgrades.save_test(s, upgrades.EngineTest("full_look", False, 3.0, "Too slow from here: 3 pictures/s"), "")
    assert "last test did not pass: Too slow from here" in upgrades.full_look_problem(s)
    assert upgrades.swap_engine(s) is None                   # never another look instead
    upgrades.save_test(s, upgrades.EngineTest("full_look", True, 25.0, "Works: 25 pictures/s"), "")
    assert upgrades.full_look_problem(s) is None
    monkeypatch.delenv("DECART_API_KEY", raising=False)
    monkeypatch.setattr(full_look, "load_key", lambda *a, **k: None)
    assert "Add your API key" in upgrades.full_look_problem(s)


def test_full_look_test_waits_for_a_slow_first_picture(monkeypatch):
    """Xmax may take up to 30 s to send its first picture: the test must wait for it."""
    from mirrorcall import upgrades
    assert upgrades.FIRST_PICTURE_WAIT_S >= 40
