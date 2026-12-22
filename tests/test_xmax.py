"""Full Look on Xmax.

Two kinds of test:
- The private link, with the test itself acting as the browser page (runs everywhere).
- The real route through a hidden Edge/Chrome with a stand-in for Xmax's SDK (runs where a browser is
  installed: the Windows build machine has Edge and Chrome). Xmax itself is never called: no key, no cost.
"""
import asyncio
import os
import base64
import json
import threading
import sys
import time
from pathlib import Path

import aiohttp
import cv2
import numpy as np
import pytest

from mirrorcall.engines import EngineParams, EngineUnavailable
from mirrorcall.engines import full_look
from mirrorcall.engines import xmax
from mirrorcall.engines.full_look import FullLookEngine
from mirrorcall.engines.xmax import XmaxBackend, find_browser
from mirrorcall.engines.xmax_fake import BAD_KEY, EMPTY_KEY, write_fake_sdk

REF = cv2.imencode(".jpg", np.full((64, 64, 3), 128, np.uint8))[1].tobytes()


def _jpeg(rgb):
    return cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))[1].tobytes()


class Page:
    """Joins the link the way bridge.js does, and records what MirrorCall sends."""

    def __init__(self, backend, token=None, answer="started"):
        self.b, self.token, self.answer = backend, token, answer
        self.start_msg = None
        self.pictures = []
        self.texts = []
        self.status = None
        self.loop = asyncio.new_event_loop()
        self.ws = None
        self._done = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        self.loop.run_until_complete(self._go())
        self._done.set()

    async def _go(self):
        while not self.b.port:
            await asyncio.sleep(0.01)
        url = f"http://127.0.0.1:{self.b.port}/ws?t={self.token or self.b.token}"
        async with aiohttp.ClientSession() as s:
            try:
                async with s.ws_connect(url) as ws:
                    self.ws = ws
                    await ws.send_str(json.dumps({"type": "hello", "userAgent": "TestPage"}))
                    async for msg in ws:
                        if msg.type == aiohttp.WSMsgType.TEXT:
                            m = json.loads(msg.data)
                            self.texts.append(m)
                            if m["type"] == "start":
                                self.start_msg = m
                                if isinstance(self.answer, dict):
                                    await ws.send_str(json.dumps(self.answer))
                                elif self.answer:
                                    await ws.send_str(json.dumps({"type": self.answer}))
                            elif m["type"] == "stop":
                                await ws.send_str(json.dumps({"type": "stopped"}))
                        elif msg.type == aiohttp.WSMsgType.BINARY:
                            self.pictures.append(msg.data)
            except aiohttp.WSServerHandshakeError as e:
                self.status = e.status

    def say(self, obj):
        data = obj if isinstance(obj, bytes) else json.dumps(obj)
        coro = self.ws.send_bytes(data) if isinstance(data, bytes) else self.ws.send_str(data)
        asyncio.run_coroutine_threadsafe(coro, self.loop).result(5)

    def wait(self, t=5):
        return self._done.wait(t)


def _backend(**kw):
    got = {"frames": [], "ticks": [], "states": [], "errors": []}
    b = XmaxBackend(kw.pop("key", "xmax-test-key-123"), REF, got["frames"].append, got["ticks"].append,
                    got["states"].append, got["errors"].append, launch=False, **kw)
    return b, got


def _until(cond, t=5):
    end = time.time() + t
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


# ---------- the private link (no browser needed) ----------
def test_link_sends_key_photo_prompt_and_pictures_both_ways():
    b, got = _backend(model="x2.2-flash")
    page = Page(b)
    b.start(5)
    m = page.start_msg
    assert m["apiKey"] == "xmax-test-key-123" and m["model"] == "x2.2-flash"
    assert m["environment"] == "global"
    assert m["prompt"] == "视频中角色替换成参考图中角色"          # Xmax's own character-swap prompt
    assert base64.b64decode(m["reference"]) == REF
    assert (m["width"], m["height"], m["fps"]) == (1280, 720, 30)
    # webcam pictures in
    img = np.zeros((720, 1280, 3), np.uint8)
    img[..., 0] = 200
    b.send(img)
    assert _until(lambda: page.pictures)
    back = cv2.imdecode(np.frombuffer(page.pictures[0], np.uint8), cv2.IMREAD_COLOR)
    assert back.shape == (720, 1280, 3) and back[..., 2].mean() > 180        # red arrives as red
    # redrawn pictures out
    out = np.zeros((704, 1280, 3), np.uint8)
    out[..., 1] = 210
    page.say(_jpeg(out))
    assert _until(lambda: got["frames"])
    assert got["frames"][0].shape == (704, 1280, 3) and got["frames"][0][..., 1].mean() > 190
    page.say({"type": "tick", "seconds": 3})
    page.say({"type": "generating"})
    assert _until(lambda: got["ticks"] == [3] and "generating" in got["states"])
    b.close()
    assert any(t["type"] == "stop" for t in page.texts)                # page is told to end the session
    assert page.wait()


def test_link_needs_the_secret_and_takes_one_page_only():
    b, _ = _backend()
    page = Page(b)
    b.start(5)
    stranger = Page(b, token="guess")
    assert stranger.wait() and stranger.status == 403
    second = Page(b)
    assert second.wait() and second.status == 403
    b.close()


def test_link_listens_on_this_computer_only_and_serves_only_its_files(tmp_path):
    b, _ = _backend(sdk_dir=write_fake_sdk(tmp_path / "sdk"))
    page = Page(b)
    b.start(5)

    async def get(path):
        async with aiohttp.ClientSession() as s:
            async with s.get(f"http://127.0.0.1:{b.port}{path}") as r:
                return r.status, await r.read()
    run = lambda p: asyncio.run(get(p))                                # noqa: E731
    assert run("/bridge.html")[0] == 200 and b"bridge.js" in run("/bridge.html")[1]
    assert run("/bridge.js")[0] == 200
    assert run("/sdk/index.js")[0] == 200
    assert run("/sdk/../../xmax.py")[0] == 404
    assert run("/sdk/%2e%2e/%2e%2e/xmax.py")[0] == 404
    b.close()


@pytest.mark.parametrize("err,words", [
    ({"code": "INVALID_API_KEY", "message": "unauthorized"}, "did not accept this API key"),
    ({"code": "NO_CREDITS", "message": "insufficient credits"}, "no credits left"),
    ({"code": "UNSAFE_IMAGE", "message": "image failed"}, "safety check refused this photo"),
    ({"code": "NETWORK_ERROR", "message": "fetch failed"}, "Could not reach Xmax"),
    ({"code": "API_ERROR", "message": "something odd"}, "could not connect: something odd"),
])
def test_problems_before_the_session_are_plain_words(err, words):
    b, _ = _backend()
    page = Page(b, answer=dict(type="error", **err))
    with pytest.raises(EngineUnavailable, match=words):
        b.start(5)
    assert page.wait()


def test_no_answer_in_time_is_reported_and_cleaned_up():
    b, _ = _backend()
    page = Page(b, answer=None)
    t0 = time.time()
    with pytest.raises(EngineUnavailable, match="did not answer in time"):
        b.start(1.0)
    assert time.time() - t0 < 6
    assert page.wait()


def test_trouble_during_a_call_reaches_full_look(monkeypatch):
    b, got = _backend()
    page = Page(b)
    b.start(5)
    page.say({"type": "error", "code": "TIMEOUT", "message": "result timeout"})
    assert _until(lambda: got["errors"]) and "did not answer in time" in got["errors"][0]
    b.close()


def test_no_browser_is_said_plainly(monkeypatch):
    monkeypatch.setenv("MIRRORCALL_BROWSER", "/no/such/browser")
    assert find_browser() is None
    b = XmaxBackend("xmax-test-key-123", REF, *(lambda *a: None,) * 4)
    with pytest.raises(EngineUnavailable, match="needs Microsoft Edge or Google Chrome"):
        b.start(2)


def test_bundled_sdk_is_the_official_one_unchanged():
    assert "7 files verified" in xmax.sdk_ok()
    src = (xmax.SDK_DIR / "index.js").read_text(encoding="utf-8")
    for name in ("XmaxClient", "createExternalVideoStream", "RealtimeVideoFormat", "x2.2-flash"):
        assert name in src
    assert "api.xmax.ai" in src                                       # the global service


def test_bundled_sdk_change_is_caught(tmp_path):
    import shutil
    d = tmp_path / "sdk"
    shutil.copytree(xmax.SDK_DIR, d)
    p = d / "index.js"
    p.write_bytes(p.read_bytes() + b"\n//x")
    with pytest.raises(RuntimeError, match="changed"):
        xmax.sdk_ok(d)


def test_page_script_uses_only_documented_sdk_parts():
    js = (xmax.ASSETS / "bridge.js").read_text(encoding="utf-8")
    for part in ("XmaxClient", "XmaxConfiguration", "XmaxEnvironment", "getCreditBalance",
                 "createStorageService", "uploadImage", "createRealtimeManager", "RealtimeConfiguration",
                 "createExternalVideoStream", "RealtimeVideoFormat", "setRemoteMediaTracksListener",
                 "startGeneration", "RealtimeContext", "setStateListener", "pushVideo", "close()"):
        assert part in js, part


# ---------- inside Full Look ----------
def test_xmax_is_a_full_look_platform_with_its_own_key_and_model(tmp_path, monkeypatch):
    monkeypatch.delenv("MIRRORCALL_FULLLOOK_PLATFORM", raising=False)
    monkeypatch.delenv("XMAX_API_KEY", raising=False)
    p = full_look.PLATFORMS["xmax"]
    assert p.default_model == "x2.2" and [m for m, _ in p.models] == ["x2.2", "x2.2-flash"]
    assert p.key_page == "https://platform.xmax.ai"
    full_look.set_platform("xmax", tmp_path)
    full_look.save_key("xmax-key-abcdef1234", tmp_path)
    full_look.set_model("x2.2-flash", tmp_path)
    full_look.set_platform("decart", tmp_path)
    full_look.save_key("decart-key-abcdef123", tmp_path)
    assert full_look.load_key(tmp_path, platform="xmax") == "xmax-key-abcdef1234"
    assert full_look.current_model(tmp_path, platform="xmax") == "x2.2-flash"
    assert full_look.load_key(tmp_path, platform="decart") == "decart-key-abcdef123"
    assert full_look.PLATFORMS["xmax"].backend() is XmaxBackend


def test_full_look_says_when_edge_is_missing(monkeypatch):
    monkeypatch.setenv("MIRRORCALL_FULLLOOK_PLATFORM", "xmax")
    monkeypatch.setenv("XMAX_API_KEY", "xmax-key-abcdef1234")
    monkeypatch.setenv("MIRRORCALL_BROWSER", "/no/such/browser")
    assert "needs Microsoft Edge or Google Chrome" in FullLookEngine.availability()
    monkeypatch.setattr(xmax, "find_browser", lambda: "edge")
    assert FullLookEngine.availability() is None


def test_full_look_live_call_through_the_link(monkeypatch):
    """The Full Look engine with Xmax: connecting card, then the redrawn pictures, then a clean stop."""
    pages = []

    def factory(*a, **kw):
        b = XmaxBackend(*a, launch=False, **kw)
        pages.append(Page(b))
        return b
    from mirrorcall.samples import sample_face
    from mirrorcall import tracking
    img = sample_face()
    eng = FullLookEngine(key="xmax-key-abcdef1234", backend_factory=factory, platform="xmax", model="x2.2")
    eng.load_reference(img, tracking.detect_once(img))
    page = pages[0]
    assert page.start_msg["model"] == "x2.2"
    first = eng.render(None, EngineParams())
    assert first.shape == (720, 1280, 3)                               # "Connecting..." card, not your face
    eng.feed_camera(img)
    assert _until(lambda: page.pictures)
    red = np.zeros((720, 1280, 3), np.uint8)
    red[..., 0] = 220
    page.say(_jpeg(red))
    assert _until(lambda: eng.stats["frames"] > 0)
    out = eng.render(None, EngineParams())
    assert out[..., 0].mean() > 190
    page.say({"type": "tick", "seconds": 7})
    assert _until(lambda: eng.stats["billed_s"] == 7)
    eng.close()
    assert page.wait()


# ---------- the real route through a hidden browser (Edge/Chrome) ----------
BROWSER = find_browser()
needs_browser = pytest.mark.skipif(not BROWSER, reason="no Edge/Chrome on this machine")


@needs_browser
def test_real_browser_route_with_stand_in_sdk():
    from mirrorcall.selfcheck import run_xmax_link
    detail = run_xmax_link(BROWSER, seconds=40)
    assert "pictures back" in detail


def _real(key, tmp_path, **kw):
    got = {"frames": [], "errors": [], "ticks": []}
    b = XmaxBackend(key, REF, got["frames"].append, got["ticks"].append, lambda s: None, got["errors"].append,
                    model="x2.2", sdk_dir=write_fake_sdk(tmp_path / "sdk"), browser=BROWSER, **kw)
    return b, got


@needs_browser
@pytest.mark.parametrize("key,words", [(BAD_KEY, "did not accept this API key"), (EMPTY_KEY, "no credits left")])
def test_real_browser_route_bad_key_and_no_credits(tmp_path, key, words):
    b, _ = _real(key, tmp_path)
    with pytest.raises(EngineUnavailable, match=words):
        b.start(40)
    assert b._proc is None or b._proc.poll() is not None               # hidden browser closed again


@needs_browser
def test_real_browser_ends_the_session_when_pictures_stop(tmp_path):
    """Billing guard: if MirrorCall stops sending (hangs), the page ends the Xmax session by itself."""
    b, got = _real("xmax-test-key-123", tmp_path, no_input_stop_s=2.0)
    b.start(40)
    img = np.zeros((720, 1280, 3), np.uint8)
    for _ in range(30):
        b.send(img)
        time.sleep(1 / 30)
    assert _until(lambda: b._stopped.is_set(), 15)
    b.close()


@needs_browser
def test_real_browser_is_gone_after_close(tmp_path):
    from mirrorcall.engines.xmax import _procs_with
    b, _ = _real("xmax-test-key-123", tmp_path)
    b.start(40)
    profile = b._profile
    marker = Path(profile).name
    assert _procs_with(marker)                                         # the hidden browser is running
    b.close()
    assert b._proc is None
    assert _until(lambda: not _procs_with(marker), 10)                 # every browser process is gone
    assert _until(lambda: not Path(profile).exists(), 10)


# ---------- PCs where the browser does not start the simple way ----------
def _fake_browser(tmp_path, body: str) -> str:
    """A stand-in browser program. On Windows a .cmd that runs Python, elsewhere a script."""
    script = tmp_path / "fake_browser.py"
    script.write_text("import os, subprocess, sys, time\nREAL = %r\nargs = sys.argv[1:]\n%s\n" % (BROWSER, body),
                      encoding="utf-8")
    if sys.platform == "win32":
        cmd = tmp_path / "fake_browser.cmd"
        cmd.write_text(f'@"{sys.executable}" "{script}" %*\r\n', encoding="utf-8")
        return str(cmd)
    sh = tmp_path / "fake_browser.sh"
    sh.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n', encoding="utf-8")
    sh.chmod(0o755)
    return str(sh)


def _ladder(tmp_path, browser):
    got = {"frames": [], "errors": []}
    b = XmaxBackend("xmax-test-key-123", REF, got["frames"].append, lambda s: None, lambda s: None,
                    got["errors"].append, sdk_dir=write_fake_sdk(tmp_path / "sdk"), browser=browser)
    return b, got


def test_browser_that_closes_at_once_gives_a_reason_and_a_log(tmp_path):
    from mirrorcall.engines.xmax import browser_log_file
    b, _ = _ladder(tmp_path, _fake_browser(tmp_path, "sys.exit(13)"))
    with pytest.raises(EngineUnavailable, match="Open log"):
        b.start(10)
    assert len(b.attempts) == 3                                         # every way was tried
    assert all("code 13" in a for a in b.attempts)
    text = browser_log_file().read_text(encoding="utf-8")
    assert "code 13" in text and "Browser found" in text
    assert "xmax-test-key-123" not in text and b.token not in text      # no key or secret in the log


@needs_browser
def test_browser_that_hands_over_to_a_second_copy_still_works(tmp_path):
    """Some PCs (Edge relaunching itself, for example run as administrator) start the real browser as a
    second program and end the first one at once. 0.6.0 called that 'closed straight away'."""
    from mirrorcall.engines.xmax import _procs_with
    body = ("kw = {'start_new_session': True} if os.name != 'nt' else {'creationflags': 0x00000008}\n"
            "subprocess.Popen([REAL] + args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, "
            "stderr=subprocess.DEVNULL, **kw)\nsys.exit(0)")
    b, got = _ladder(tmp_path, _fake_browser(tmp_path, body))
    b.start(40)
    assert "page opened" in b.attempts[0]
    marker = Path(b._profile).name
    img = np.zeros((720, 1280, 3), np.uint8)
    for _ in range(60):
        b.send(img)
        time.sleep(1 / 30)
    assert _until(lambda: got["frames"], 10)
    b.close()
    assert _until(lambda: not _procs_with(marker), 10)                 # the second copy is closed too


@needs_browser
def test_browser_that_refuses_hidden_mode_uses_the_next_way(tmp_path):
    """A company rule (Edge policy HeadlessModeEnabled=0) or an old browser refuses the first way."""
    body = ("if '--headless=new' in args: sys.exit(1)\n"
            "os.execv(REAL, [REAL] + args) if os.name != 'nt' else sys.exit(subprocess.call([REAL] + args))")
    b, got = _ladder(tmp_path, _fake_browser(tmp_path, body))
    b.start(40)
    assert "code 1" in b.attempts[0] and "page opened" in b.attempts[1]
    b.close()


# ---------- the real Xmax SDK in a real browser, against Xmax's real service (build machine only) ----------
@needs_browser
@pytest.mark.skipif(os.environ.get("MIRRORCALL_ONLINE_TESTS") != "1", reason="online test (build machine only)")
def test_real_sdk_reaches_xmax_and_a_wrong_key_is_refused_plainly():
    """The official SDK loads in the hidden browser and asks Xmax; a made-up key must come back as a plain
    'key not accepted' message. Costs nothing: Xmax refuses the key before any session starts."""
    b = XmaxBackend("mirrorcall-build-check-not-a-real-key", REF, *(lambda *a: None,) * 4, model="x2.2",
                    browser=BROWSER)
    with pytest.raises(EngineUnavailable) as e:
        b.start(40)
    msg = str(e.value)
    print("Xmax answered:", msg, b.hello)
    if "Could not reach Xmax" in msg:
        pytest.skip("Xmax could not be reached from this machine")
    assert "did not accept this API key" in msg
