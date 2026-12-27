"""The website studio's features in the desktop app: video quality, buying minutes, a look on elsewhere,
Blur my room, Virtual Worlds, Record a video, Clean view, and the video service's name kept from customers."""
import json
import re
import subprocess
import time

import cv2
import numpy as np
import pytest

from mirrorcall import account, look_quality, worlds
from mirrorcall.background import Backdrop
from mirrorcall.engines import minutes
from mirrorcall.engines.base import EngineUnavailable
from mirrorcall.engines.minutes import MinutesBackend, neutral
from test_account import PW, FakeSite, FakeXmax  # noqa: F401  (same fake website)


@pytest.fixture
def site(tmp_path, monkeypatch):
    s = FakeSite()
    monkeypatch.setenv("MIRRORCALL_SITE", s.url)
    monkeypatch.setenv("MIRRORCALL_HOME", str(tmp_path))
    yield s
    s.httpd.shutdown()


def _backend(tmp_path, **kw):
    return MinutesBackend(account.load_token(tmp_path), b"jpeg", lambda f: None, lambda s: None, lambda s: None,
                          kw.pop("on_error", lambda e: None), xmax_factory=FakeXmax, beat_s=5, **kw)


# ---------- video quality ----------
def test_quality_goes_to_the_website(site, tmp_path, monkeypatch):
    account.sign_in("ada@test.dev", PW, root=tmp_path)
    monkeypatch.setitem(minutes.OPTIONS, "quality", "smooth")
    b = _backend(tmp_path)
    b.start(5)
    assert site.starts[-1]["quality"] == "smooth" and FakeXmax.made[-1].model == "x2.2-flash"
    b.close()
    monkeypatch.setitem(minutes.OPTIONS, "quality", "sharp")
    b = _backend(tmp_path)
    b.start(5)
    assert site.starts[-1]["quality"] == "sharp" and FakeXmax.made[-1].model == "x2.2"
    b.close()


def test_auto_quality_learns_from_the_last_session(tmp_path):
    assert look_quality.choose("auto", tmp_path) == "sharp"          # a computer starts Sharp
    assert look_quality.choose("smooth", tmp_path) == "smooth"
    w = look_quality.Watch("sharp", tmp_path)
    for t in range(0, 7):
        assert w.feed(9.0, now=t) == ""                            # slow, but not for 8 seconds yet
    w.feed(25.0, now=7)                                            # back to normal: starts counting again
    for t in range(8, 17):
        w.feed(9.0, now=t)
    assert w.verdict == "weak" and look_quality.choose("auto", tmp_path) == "smooth"
    w = look_quality.Watch("smooth", tmp_path)
    for t in range(0, 31):
        w.feed(29.0, now=t)
    assert w.verdict == "strong" and look_quality.choose("auto", tmp_path) == "sharp"
    look_quality.remember("weak", tmp_path, now=time.time() - 4 * 86400)   # older than 3 days: forgotten
    assert look_quality.choose("auto", tmp_path) == "sharp"


# ---------- a look already on elsewhere ----------
def test_live_elsewhere_is_asked_not_taken(site, tmp_path, monkeypatch):
    account.sign_in("ada@test.dev", PW, root=tmp_path)
    assert account.live_elsewhere(tmp_path) is False
    site.elsewhere = True
    assert account.live_elsewhere(tmp_path) is True
    site.busy_once = True
    monkeypatch.setitem(minutes.OPTIONS, "takeover", False)          # the person said No
    b = _backend(tmp_path)
    with pytest.raises(EngineUnavailable) as e:
        b.start(5)
    assert "already on" in str(e.value) and not site.live
    site.busy_once = True
    monkeypatch.setitem(minutes.OPTIONS, "takeover", True)           # the person said Yes
    b = _backend(tmp_path)
    b.start(5)
    assert site.starts[-1].get("takeover") is True and site.live
    b.close()


# ---------- buying minutes ----------
def test_prices_and_messages_match_the_website(site, tmp_path):
    p = account.load_prices(tmp_path)
    assert [k.name for k in p.packs] == ["Starter", "Standard"] and p.currency == "NGN" and p.custom_rate == 2000
    std = p.packs[1]
    assert std.minutes_label == "50 minutes + 10 free"
    msg = account.buy_message(std, p.currency, "ada@test.dev")
    assert msg == ("Hello, I'd like to buy the Standard pack (50 minutes + 10 free, \u20a690,000) for MirrorCall. "
                   "My MirrorCall account email is ada@test.dev.")
    assert account.custom_message(1, p, "") == ("Hello, I'd like to buy 1 minute (\u20a62,000) for MirrorCall. "
                                                  "My MirrorCall account email is: ")
    assert "2 free test minutes" in account.trial_message("ada@test.dev")
    url = account.whatsapp_url(p.whatsapp, msg)
    assert url.startswith("https://wa.me/2348144688722?text=Hello%2C%20I") and " " not in url
    assert account.telegram_url(p.telegram) == "https://t.me/Brainjr2020"
    site.prices = None                                               # website down: the last prices seen
    assert account.load_prices(tmp_path).packs[0].price == 45000


def test_odd_prices_from_the_website_are_cleaned():
    p = account.parse_prices({"prices": {"currency": "<b>", "packs": [{"name": "x", "minutes": "a"}, "junk",
                                                                      {"name": "Ok", "minutes": 5, "price": 10}]},
                              "contact": {"whatsapp": "+234 (0) abc", "telegram": "a"}})
    assert p.currency == "NGN" and [k.name for k in p.packs] == ["Ok"]
    assert p.whatsapp == "2340" and p.telegram == "Brainjr2020"


def test_buy_dialog(site, tmp_path):
    from PySide6.QtWidgets import QApplication
    from mirrorcall.ui.buy import BuyDialog
    QApplication.instance() or QApplication([])
    account.sign_in("ada@test.dev", PW, root=tmp_path)
    d = BuyDialog(None, prices=account.load_prices(tmp_path))
    opened, copied = [], []
    d.open_url, d.copy = opened.append, copied.append
    d.pack_rows[1].wa.click()
    assert "Standard%20pack" in opened[-1] and "ada%40test.dev" in opened[-1]
    d.pack_rows[0].tg.click()
    assert opened[-1] == "https://t.me/Brainjr2020" and "Starter pack" in copied[-1] and "copied" in d.hint.text()
    d.custom.setValue(7)
    d.custom_row.wa.click()
    assert "7%20minutes" in opened[-1] and "14%2C000" in opened[-1]
    assert d.custom.maximum() == 29                                  # below the smallest pack
    d.trial_row.wa.click()
    assert "2%20free%20test%20minutes" in opened[-1]
    d.close()


# ---------- the video service's name ----------
def test_customers_never_see_the_service_name():
    for m in ["Your Xmax account has no credits left. Add credits at platform.xmax.ai.",
              "Xmax did not accept this API key. Check it at platform.xmax.ai.",
              "Xmax's safety check refused this photo. Try a different photo of the same person.",
              "Full Look (Xmax) could not open its private link on this computer.",
              "Could not reach Xmax. Check your internet and try again."]:
        out = neutral(m)
        assert "xmax" not in out.lower() and out[0].isupper(), out
    assert "run out" in neutral("Your Xmax account has no credits left.")


def test_account_users_see_only_mirrorcall_minutes(site, tmp_path, monkeypatch):
    from mirrorcall.engines import full_look
    from mirrorcall.ui.upgradespage import UpgradesPage
    account.sign_in("ada@test.dev", PW, root=tmp_path)
    full_look.set_platform("minutes", tmp_path)
    monkeypatch.setattr(full_look, "current_platform", lambda root=None: "minutes")
    monkeypatch.setattr(full_look, "load_key", lambda root=None, platform=None: None)
    assert UpgradesPage.visible_platforms() == ["minutes"]


# ---------- Blur my room and Virtual Worlds ----------
def _person_middle(rgb):
    """Fake outline: a person in the middle of the frame, from 30% down to the bottom."""
    h, w = rgb.shape[:2]
    m = np.zeros((h, w), np.float32)
    m[int(h * 0.3):, int(w * 0.35):int(w * 0.65)] = 1.0
    return m


def _scene(w=1280, h=853):
    img = np.zeros((h, w, 3), np.uint8)
    img[:, :, 0] = np.linspace(0, 255, w, dtype=np.uint8)[None, :]   # red rises left to right
    img[:, :, 1] = np.linspace(0, 255, h, dtype=np.uint8)[:, None]   # green rises top to bottom
    return img


def test_blur_my_room_blurs_only_the_room():
    frame = np.zeros((360, 640, 3), np.uint8)
    frame[:, ::2] = 255                                              # sharp stripes everywhere
    b = Backdrop(segmenter_factory=lambda: _person_middle)
    b.set_mode("blur")
    assert b.has_image and b.mode == "blur"
    out = b.apply(frame)
    room, person = out[20:80, 20:150].astype(float), out[250:340, 280:360].astype(float)
    assert room.std() < 40 and person.std() > 100                    # room blurred, person kept sharp


def test_world_places_the_person_and_moves_slowly():
    t = [0.0]
    b = Backdrop(segmenter_factory=lambda: _person_middle, clock=lambda: t[0])
    sc = _scene()
    b.set_mode("world", sc, worlds.fit_for("office"))
    frame = np.full((720, 1280, 3), 77, np.uint8)
    out = b.apply(frame)
    assert out.shape == frame.shape
    assert abs(int(out[600, 640, 0]) - 77) < 3                      # the person (grey) is still there
    assert out[50, 100, 0] < out[50, 1180, 0]                       # the scene shows behind, left to right
    assert b._place is not None and abs(b._place.s - 1) < 1e-6      # head lower than 15%: not shrunk


def test_place_person_rules():
    fit = worlds.fit_for("office")
    close = worlds.Box(top=0.05, bottom=1.0, left=0.3, right=0.7, cx=0.5, area=0.3)
    p = worlds.place_person(close, fit)
    assert 0.72 <= p.s < 1 and p.oy == 1.0                         # sitting close: a little smaller, from the bottom
    side = worlds.Box(top=0.3, bottom=1.0, left=0.0, right=0.4, cx=0.2, area=0.2)
    assert worlds.place_person(side, fit).dx == 0                  # cut by the left edge: never moved sideways
    off = worlds.Box(top=0.3, bottom=1.0, left=0.05, right=0.35, cx=0.2, area=0.2)
    assert worlds.place_person(off, fit).dx == pytest.approx(0.18)  # moved toward the spot, at most 18%
    m = np.zeros((90, 160), np.float32)
    m[30:, 50:110] = 1
    box = worlds.person_box(m)
    assert box.top == pytest.approx(30 / 90) and box.bottom == 1.0 and box.cx == pytest.approx(80 / 160, abs=0.01)
    assert worlds.person_box(np.zeros((90, 160), np.float32)) is None


def test_scenes_list_only_pictures_that_are_there(tmp_path):
    (tmp_path / "worlds.json").write_text(json.dumps({"scenes": [{"key": "beach", "title": "Beach"},
                                                                 {"key": "../x", "title": "bad"},
                                                                 {"key": "office", "title": "Office"}]}))
    cv2.imwrite(str(tmp_path / "office.jpg"), _scene())
    got = worlds.scenes(tmp_path)
    assert [s.key for s in got] == ["office"] and got[0].thumb is None


# ---------- Record a video ----------
def _streams(path):
    from mirrorcall.recorder import ffmpeg_exe
    r = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", str(path)], capture_output=True, text=True)
    return r.stderr


class FakeMic:
    def __init__(self, cb):
        self.cb, self.on = cb, False

    def start(self):
        import threading
        self.on = True

        def run():
            while self.on:
                self.cb(np.full((480, 1), 1000, np.int16))          # 10 ms of a quiet tone
                time.sleep(0.01)
        threading.Thread(target=run, daemon=True).start()

    def stop(self):
        self.on = False

    def close(self):
        pass


@pytest.mark.parametrize("shape,size", [("wide", "1280x720"), ("tall", "404x720")])
def test_record_a_video(tmp_path, shape, size):
    from mirrorcall.recorder import Recorder
    rec = Recorder((1280, 720), 20, shape=shape, voice=True, out_dir=tmp_path, mic_factory=FakeMic,
                   look_delay_ms=lambda: 350.0)
    rec.start()
    frame = np.zeros((720, 1280, 3), np.uint8)
    t0 = time.monotonic()
    while time.monotonic() - t0 < 1.6:
        frame = frame.copy()
        frame[:, :, 0] = int((time.monotonic() - t0) * 100) % 255
        rec.push(frame)
        time.sleep(0.03)
    path = rec.stop()
    assert path is not None and path.exists() and path.suffix == ".mp4", rec.error
    info = _streams(path)
    assert "Video: h264" in info and size in info and "Audio: aac" in info, info
    dur = re.search(r"Duration: (\d+):(\d+):([\d.]+)", info)
    assert 1.2 < float(dur.group(3)) < 2.6
    assert rec.voice_delay_s() == pytest.approx(0.35)               # the look's own delay
    assert not list(tmp_path.glob(".recording-*"))                  # nothing left behind


def test_record_stops_at_the_limit_and_without_voice(tmp_path):
    from mirrorcall.recorder import Recorder
    hit = []
    rec = Recorder((640, 360), 10, voice=False, out_dir=tmp_path, max_s=0.6, on_limit=lambda: hit.append(1))
    rec.start()
    rec.push(np.full((360, 640, 3), 128, np.uint8))
    time.sleep(1.2)
    assert not rec.running and hit
    path = rec.stop()
    info = _streams(path)
    assert "Video: h264" in info and "Audio" not in info


def test_record_and_clean_view_on_the_live_page(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication
    from mirrorcall.ui.pages import LivePage
    from mirrorcall.ui.state import AppState
    QApplication.instance() or QApplication([])
    monkeypatch.setenv("MIRRORCALL_VIDEOS", str(tmp_path))
    st = AppState()
    st.settings.record_voice = False

    class FakePipe:
        recorder = None
        look_showing = False
        running = True

        class stats:
            latency_ms = 300.0
            status, fps, error, notice, vcam = "Running", 20.0, None, None, "on"

        def latest(self):
            return np.full((720, 1280, 3), 90, np.uint8), None, None

        def stop(self):
            self.running = False
    pipe = FakePipe()
    st.pipeline = pipe
    page = LivePage(st, lambda: None)
    try:
        page.toggle_record()                                        # waits for the look to show
        page.tick()
        assert page._rec_pending and page.recorder is None and "starts as soon" in page.rec_lbl.text()
        pipe.look_showing = True
        page.tick()
        assert page.recorder is not None and pipe.recorder is page.recorder
        for _ in range(10):
            pipe.recorder.push(pipe.latest()[0])
            time.sleep(0.05)
        page.tick()
        assert "REC 0:0" in page.rec_lbl.text() and page.rec_btn.text() == "Stop recording"
        page.toggle_record()
        assert page.recorder is None and pipe.recorder is None and "ready" in page.rec_lbl.text()
        assert list(tmp_path.glob("MirrorCall *.mp4"))
        page.open_clean_view()
        assert page.clean is not None and page.clean.isFullScreen()
        page.clean.tick()
        assert page.clean.pic.pixmap() is not None and not page.clean.pic.pixmap().isNull()
        page.clean.close()
    finally:
        st.pipeline = None
        page.close()
