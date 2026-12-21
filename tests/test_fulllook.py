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
    monkeypatch.setenv("MIRRORCALL_FULLLOOK_PLATFORM", "decart")       # tests below that use fal say so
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
    monkeypatch.setattr(full_look, "store_path", lambda root=None: tmp_path / "full_look.json")
    monkeypatch.setenv("MIRRORCALL_FULLLOOK_PLATFORM", "decart")
    cloud.forget_code()
    st = AppState()
    st._gpus = []
    st.settings.look_mode = "swap"
    (st.settings.extra or {}).pop("engine_tests", None)
    page = UpgradesPage(st, lambda: None)
    page.show()
    try:
        assert page.full_lbl.text() == "No Decart key yet." and not page.look_box.model().item(1).isEnabled()
        assert "platform.decart.ai" in page.platform_lbl.text()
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
        monkeypatch.delenv("MIRRORCALL_FULLLOOK_PLATFORM")
        page.platform_box.setCurrentIndex(page._platform_ids.index("fal"))   # switch platform
        assert full_look.current_platform() == "fal" and "fal.ai/dashboard/keys" in page.platform_lbl.text()
        assert page.full_lbl.text() == "No fal.ai key yet." and st.settings.look_mode == "swap"
        fal_models = [page.model_box.itemData(i) for i in range(page.model_box.count())]
        assert fal_models == [m for m, _ in full_look.PLATFORMS["fal"].models]          # fal's own models
        page.platform_box.setCurrentIndex(page._platform_ids.index("decart"))
        assert page.model_box.currentData() == "lucy-2.6"                             # newest by default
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


# ---------- fal.ai plug-in: real WebRTC video against a local stand-in for fal + Decart ----------
# The stand-in speaks the same steps as fal's own Lucy client (@fal-ai/client 1.11, src/realtime/lucy.js):
# token -> msgpack WebSocket at /<app>/realtime -> first message = model input -> "ready" (ICE servers in
# it, in a separate "iceservers" message, or none) -> client "offer" -> "icecandidate"s + "answer".
# It sends nothing Decart-only (no generation_started / set_image_ack), so tests prove what fal sends.
class _Stun:
    """A tiny STUN server on this machine, so the ICE servers fal gives answer fast in tests."""

    def __init__(self, loop):
        self.hits = 0
        stun_self = self

        class P(asyncio.DatagramProtocol):
            def connection_made(self, t):
                self.t = t

            def datagram_received(self, data, addr):
                from aioice import stun
                req = stun.parse_message(data)
                stun_self.hits += 1
                resp = stun.Message(message_method=req.message_method, message_class=stun.Class.RESPONSE,
                                    transaction_id=req.transaction_id)
                resp.attributes["XOR-MAPPED-ADDRESS"] = addr
                self.t.sendto(bytes(resp), addr)
        tr, _ = asyncio.run_coroutine_threadsafe(
            loop.create_datagram_endpoint(P, local_addr=("127.0.0.1", 0)), loop).result(5)
        self.url = f"stun:127.0.0.1:{tr.get_extra_info('sockname')[1]}"


class FakeFal:
    """fal + Decart stand-in with a real WebRTC peer (aiortc) that sends back each webcam picture redrawn
    (tinted + the reference photo in the corner).

    ice: "ready" (servers inside "ready", camelCase iceServers), "separate" (a later "iceservers" message,
    lower-case key), "none" (no servers: the client must fall back after its 1 s grace).
    early_candidates: send our ICE candidates before the answer (the client must keep them).
    double_answer: send the answer twice (the client must ignore the repeat).
    json_frames: send JSON text frames instead of msgpack (fal's client reads both).
    fail: None | "bad_key" | "locked" | "x_fal_error" | "model_error".
    """
    APPS = ("lucy-2-5", "lucy-2-6")
    KEY = "fal_test_key_1234567890"

    def __init__(self, ice="ready", early_candidates=False, double_answer=False, json_frames=False, fail=None):
        from aiohttp import web
        s = socket.socket(); s.bind(("127.0.0.1", 0)); self.port = s.getsockname()[1]; s.close()
        self.ice, self.early, self.double, self.json_frames, self.fail = (ice, early_candidates, double_answer,
                                                                          json_frames, fail)
        self.first = None
        self.offer_sdp = None
        self.token_apps = None
        self.path = None
        self.frames_in = 0
        self.loop = asyncio.new_event_loop()
        self.pcs = []
        app = web.Application()
        app.router.add_post("/tokens/", self.token)
        app.router.add_get("/decart/{alias}/realtime", self.ws)
        self.runner = web.AppRunner(app)

        def run():
            asyncio.set_event_loop(self.loop)
            self.loop.run_until_complete(self.runner.setup())
            self.loop.run_until_complete(web.TCPSite(self.runner, "127.0.0.1", self.port).start())
            self.loop.run_forever()
        threading.Thread(target=run, daemon=True).start()
        time.sleep(0.5)
        self.stun = _Stun(self.loop)

    async def token(self, request):
        from aiohttp import web
        if self.fail == "bad_key" or request.headers.get("Authorization") != f"Key {self.KEY}":
            return web.json_response({"detail": "No user found for Key ID and Secret"}, status=401)
        if self.fail == "locked":
            return web.json_response({"detail": "User is locked. Reason: Exhausted balance. Top up your "
                                                "balance at fal.ai/dashboard/billing."}, status=403)
        body = await request.json()
        self.token_apps = body["allowed_apps"]
        assert isinstance(body["token_expiration"], int)
        return web.json_response("jwt123")                     # fal answers with the bare token string

    async def _send(self, ws, m):
        import msgpack
        if self.json_frames:
            await ws.send_str(json.dumps(m))
        else:
            await ws.send_bytes(msgpack.packb(m, use_bin_type=True))

    async def ws(self, request):
        import msgpack
        from aiohttp import web
        from aiortc import MediaStreamTrack, RTCPeerConnection, RTCSessionDescription
        alias = request.match_info["alias"]
        self.path = request.path
        if alias not in self.APPS:
            return web.json_response({"detail": "Application not found"}, status=404)
        assert request.query.get("fal_jwt_token") == "jwt123" and self.token_apps == [alias]
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        fake = self

        class Redraw(MediaStreamTrack):
            kind = "video"

            def __init__(self, src, ref):
                super().__init__()
                self.src, self.ref = src, ref

            async def recv(self):
                import av
                f = await self.src.recv()
                fake.frames_in += 1
                img = f.to_ndarray(format="rgb24")
                out = (img.astype(np.float32) * 0.6 + np.array([90, 20, 120]) * 0.4).astype(np.uint8)
                out[20:180, 20:180] = cv2.resize(self.ref, (160, 160))
                nf = av.VideoFrame.from_ndarray(out, format="rgb24")
                nf.pts, nf.time_base = f.pts, f.time_base
                return nf
        pc = None
        servers = [{"urls": self.stun.url}]
        async for msg in ws:
            m = msgpack.unpackb(msg.data, raw=False)             # the client always sends msgpack
            if self.first is None:
                self.first = m
                assert set(m) == {"prompt", "reference_image_url", "enable_prompt_expansion"}, m
                if self.fail == "x_fal_error":
                    await ws.send_str(json.dumps({"type": "x-fal-error", "error": "INSUFFICIENT_BALANCE",
                                                  "reason": "Exhausted balance"}))
                    continue
                if self.fail == "model_error":
                    await self._send(ws, {"type": "error", "error": "reference image is smaller than 512x512"})
                    continue
                ref_b64 = m["reference_image_url"].split(",", 1)[1]
                ref = cv2.cvtColor(cv2.imdecode(np.frombuffer(base64.b64decode(ref_b64), np.uint8), 1),
                                   cv2.COLOR_BGR2RGB)
                if self.ice == "ready":
                    await self._send(ws, {"type": "ready", "iceServers": servers})
                elif self.ice == "separate":
                    await self._send(ws, {"type": "ready"})
                    await asyncio.sleep(0.2)
                    await self._send(ws, {"type": "iceservers", "iceservers": servers})
                else:
                    await self._send(ws, {"type": "ready"})
            elif m.get("type") == "offer":
                self.offer_sdp = m["sdp"]
                pc = RTCPeerConnection()
                self.pcs.append(pc)

                @pc.on("track")
                def on_track(track):
                    pc.addTrack(Redraw(track, ref))
                await pc.setRemoteDescription(RTCSessionDescription(sdp=m["sdp"], type="offer"))
                await pc.setLocalDescription(await pc.createAnswer())
                sdp = pc.localDescription.sdp
                if self.early:                                   # candidates first, answer later
                    for line in sdp.splitlines():
                        if line.startswith("a=candidate:"):
                            await self._send(ws, {"type": "icecandidate", "candidate": {
                                "candidate": line[2:], "sdpMid": "0", "sdpMLineIndex": 0}})
                    await asyncio.sleep(0.3)
                await self._send(ws, {"type": "answer", "sdp": sdp})
                if self.double:
                    await self._send(ws, {"type": "answer", "sdp": sdp})
        if pc is not None:
            await pc.close()
        return ws

    def stop(self):
        async def down():
            for pc in self.pcs:
                await pc.close()
            await self.runner.cleanup()
        try:
            asyncio.run_coroutine_threadsafe(down(), self.loop).result(timeout=5)
        except Exception:
            pass
        self.loop.call_soon_threadsafe(self.loop.stop)


def _point_fal_client_at(monkeypatch, srv):
    import fal_client.client as fc
    monkeypatch.setattr(fc, "REST_URL", f"http://127.0.0.1:{srv.port}")
    monkeypatch.setattr(fc, "REALTIME_URL_FORMAT", f"ws://127.0.0.1:{srv.port}/")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    for v in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(v, raising=False)


@pytest.fixture
def fal_server(monkeypatch):
    srv = FakeFal()
    _point_fal_client_at(monkeypatch, srv)
    yield srv
    srv.stop()


def _run_fal(srv, model=None, frames=15):
    from mirrorcall.engines.fal_lucy import FalLucyBackend
    img, lm = _face()
    ref = full_look.reference_jpeg(img, lm)
    got, errs, ticks = [], [], []
    b = FalLucyBackend(FakeFal.KEY, ref, got.append, ticks.append, lambda s: None, errs.append, model=model)
    b.start(timeout=20)
    cam = full_look.fit_16x9(img)
    t0 = time.time()
    while len(got) < frames and time.time() - t0 < 20:
        b.send(cam)
        time.sleep(0.04)
    time.sleep(1.2)
    b.close()
    return ref, got, errs, ticks, b


def test_fal_plugin_real_webrtc_video(fal_server):
    """Our fal plug-in end to end, the way fal's own Lucy client does it: token -> realtime socket ->
    model input -> ready (+ ICE servers) -> WebRTC offer/answer -> webcam out, redrawn video back."""
    from mirrorcall.engines import fal_lucy
    ref, got, errs, ticks, b = _run_fal(fal_server)
    assert fal_server.path == "/decart/lucy-2-5/realtime" and fal_server.token_apps == ["lucy-2-5"]
    assert fal_server.first == {"prompt": fal_lucy.PROMPT, "reference_image_url": fal_lucy._data_uri(ref),
                                "enable_prompt_expansion": True}
    assert "m=video" in fal_server.offer_sdp and "a=sendrecv" in fal_server.offer_sdp
    assert b.ice_urls == [fal_server.stun.url]             # the ICE servers fal sent are the ones used
    assert fal_server.frames_in > 10
    assert len(got) >= 15, (len(got), errs)
    assert ticks and ticks[-1] >= 1                        # seconds count starts with the first picture
    out = got[-1]
    assert out.shape[1] == 1280 and out.shape[0] == 720
    # it really is the redrawn picture: tinted, with the reference photo in the corner
    corner = cv2.resize(cv2.cvtColor(cv2.imdecode(np.frombuffer(ref, np.uint8), 1), cv2.COLOR_BGR2RGB), (160, 160))
    assert np.abs(out[20:180, 20:180].astype(int) - corner.astype(int)).mean() < 25


@pytest.mark.parametrize("kwargs", [
    {"ice": "separate"},                                   # ICE servers in their own message
    {"ice": "none"},                                       # no ICE servers: fall back after 1 s
    {"early_candidates": True, "double_answer": True},     # candidates before the answer, answer twice
    {"json_frames": True},                                 # JSON text frames instead of msgpack
])
def test_fal_plugin_every_way_fal_may_answer(monkeypatch, kwargs):
    from mirrorcall.engines import fal_lucy
    srv = FakeFal(**kwargs)
    _point_fal_client_at(monkeypatch, srv)
    if kwargs.get("ice") == "none":
        monkeypatch.setattr(fal_lucy, "FALLBACK_ICE", [{"urls": srv.stun.url}])   # stands in for Google's
    try:
        _, got, errs, _, b = _run_fal(srv)
        assert len(got) >= 15 and not errs, (len(got), errs)
        if kwargs.get("ice") in ("separate", "none"):
            assert b.ice_urls == [srv.stun.url]
    finally:
        srv.stop()


def test_fal_plugin_reaches_the_chosen_model(fal_server):
    _, got, errs, _, _ = _run_fal(fal_server, model="decart/lucy-2-6", frames=5)
    assert fal_server.path == "/decart/lucy-2-6/realtime" and fal_server.token_apps == ["lucy-2-6"]
    assert len(got) >= 5, errs


def test_fal_plugin_in_a_live_call(fal_server, monkeypatch):
    """Full Look on the fal platform inside the real pipeline (the app as used)."""
    monkeypatch.setattr(full_look, "DecartBackend", DecartBackend)        # not the stand-in: real plug-ins
    monkeypatch.setenv("MIRRORCALL_FULLLOOK_PLATFORM", "fal")
    monkeypatch.setenv("FAL_API_KEY", FakeFal.KEY)
    img, lm = _face()
    p = _pipeline(img, lm)
    p.start()
    t0 = time.time()
    while time.time() - t0 < 20 and (p._engine is None or getattr(p._engine, "name", "") != "full_look"
                                       or p._engine.stats["frames"] < 30 or p._engine.stats["billed_s"] < 1):
        time.sleep(0.5)
    st = p.stats
    estats = dict(p._engine.stats) if getattr(p._engine, "name", "") == "full_look" else {}
    out, _, _ = p.latest()
    p.stop()
    assert st.error is None and st.engine == "full_look", (st.error, st.notice)
    assert estats.get("frames", 0) >= 30 and estats.get("billed_s", 0) >= 1, estats
    assert out is not None


@pytest.mark.parametrize("fail,key,model,words", [
    ("bad_key", "fal_wrong_key_1234567890", None, "did not accept this API key"),
    ("locked", FakeFal.KEY, None, "no credits"),
    ("x_fal_error", FakeFal.KEY, None, "no credits"),
    ("model_error", FakeFal.KEY, None, "smaller than 512x512"),
    (None, FakeFal.KEY, "decart/lucy-2-1", "no longer offers this Lucy model"),
])
def test_fal_plugin_problems_in_plain_words(monkeypatch, fail, key, model, words):
    from mirrorcall.engines.fal_lucy import FalLucyBackend
    img, lm = _face()
    ref = full_look.reference_jpeg(img, lm)
    srv = FakeFal(fail=fail)
    _point_fal_client_at(monkeypatch, srv)
    try:
        b = FalLucyBackend(key, ref, lambda f: None, lambda s: None, lambda s: None, lambda e: None, model=model)
        with pytest.raises(EngineUnavailable, match=words):
            b.start(timeout=15)
    finally:
        srv.stop()


def test_lucy_on_fal_goes_away_on_dec_27(monkeypatch):
    from datetime import date
    models = (("decart/lucy-2-5", "Lucy 2.5"), ("decart/lucy-2-6", "Lucy 2.6"), ("lucy-2.6", "Decart's own"))
    assert [m for m, _ in full_look._offered(models, date(2026, 12, 26))] == ["decart/lucy-2-5", "decart/lucy-2-6",
                                                                              "lucy-2.6"]
    assert [m for m, _ in full_look._offered(models, date(2026, 12, 27))] == ["lucy-2.6"]   # Decart direct stays
    if date.today() < full_look.FAL_LUCY_ENDS:
        assert full_look.PLATFORMS["fal"].default_model == "decart/lucy-2-5"   # fal's own client default
    # after the date: fal shows no model and Full Look says to choose Decart (direct)
    empty = full_look.Platform("fal", "fal.ai", "", "", lambda: None, ())
    monkeypatch.setitem(full_look.PLATFORMS, "fal", empty)
    monkeypatch.setenv("MIRRORCALL_FULLLOOK_PLATFORM", "fal")
    monkeypatch.setenv("FAL_API_KEY", "fal_key_abcdefghijklmnop")
    assert "Decart (direct)" in FullLookEngine.availability()


def test_platforms_keep_their_own_keys(tmp_path, monkeypatch):
    monkeypatch.delenv("DECART_API_KEY", raising=False)
    monkeypatch.delenv("FAL_API_KEY", raising=False)
    monkeypatch.delenv("MIRRORCALL_FULLLOOK_PLATFORM", raising=False)
    (tmp_path / "decart_key.txt").write_text("dk_old_abcdefghijklmnop")      # an older version's key
    assert full_look.current_platform(tmp_path) == "decart"                  # moved over, still used
    assert full_look.load_key(tmp_path) == "dk_old_abcdefghijklmnop"
    full_look.set_platform("fal", tmp_path)
    assert full_look.load_key(tmp_path) is None
    full_look.save_key("fal_key_abcdefghijklmnop", tmp_path)
    assert full_look.load_key(tmp_path) == "fal_key_abcdefghijklmnop"
    assert full_look.load_key(tmp_path, platform="decart") == "dk_old_abcdefghijklmnop"
    full_look.forget_key(tmp_path)
    assert full_look.load_key(tmp_path) is None and full_look.load_key(tmp_path, platform="decart")
    assert set(full_look.PLATFORMS) >= {"fal", "decart"}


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
    full_look.set_platform("fal", tmp_path)
    assert full_look.current_model(tmp_path) == full_look.PLATFORMS["fal"].default_model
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
    st._gpus = []
    res, _ = upgrades.test_full_look(seconds=1.5)
    assert res.ok, res.message
    upgrades.save_test(st.settings, res, "")
    st.settings.look_mode = "full"
    page = UpgradesPage(st, lambda: None)
    page.show()
    try:
        assert st.chosen_engine() == "full_look"
        page.model_box.setCurrentIndex(page.model_box.findData("lucy-2.5"))
        app.processEvents()
        assert full_look.current_model() == "lucy-2.5"
        assert "full_look" not in upgrades.saved_tests(st.settings)          # must be tested again
        assert st.settings.look_mode == "swap" and st.chosen_engine() != "full_look"
    finally:
        page.close()
        (st.settings.extra or {}).pop("engine_tests", None)
        st.settings.look_mode = "swap"
        st.settings.save()
