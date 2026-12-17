"""Your own background picture: saving it, fitting it, putting it behind you, live in a call."""
import time

import cv2
import numpy as np
import pytest

from mirrorcall import background as bgm
from mirrorcall.background import Backdrop, cover

GREEN = (20, 200, 60)


def _write(path, w, h, color=GREEN):
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = color
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return path


def _left_half_person(rgb):
    """Fake person outline: the left half of the picture is the person."""
    m = np.zeros(rgb.shape[:2], np.float32)
    m[:, : rgb.shape[1] // 2] = 1.0
    return m


def test_cover_fills_without_stretching():
    pic = np.zeros((400, 400, 3), np.uint8)
    pic[:, :200] = 255                      # left half white, right half black
    out = cover(pic, 1280, 720)
    assert out.shape == (720, 1280, 3)
    # square picture fills the width; top/bottom are cut, the left/right split stays in the middle
    assert out[:, :600].mean() > 250 and out[:, 680:].mean() < 5


def test_save_background_checks_and_keeps_a_copy(tmp_path):
    bgm.remove_saved()
    rgb, msg = bgm.save_background(tmp_path / "missing.jpg")
    assert rgb is None and "Could not open" in msg
    (tmp_path / "junk.jpg").write_bytes(b"not a picture")
    assert bgm.save_background(tmp_path / "junk.jpg")[0] is None
    rgb, msg = bgm.save_background(_write(tmp_path / "tiny.png", 300, 200))
    assert rgb is None and "too small" in msg
    rgb, msg = bgm.save_background(_write(tmp_path / "big.png", 3840, 2160))
    assert rgb is not None and max(rgb.shape[:2]) == 1920 and msg == "Background picture set."
    saved = bgm.load_saved()
    assert saved is not None and saved.shape == rgb.shape
    assert np.abs(saved.astype(int) - np.array(GREEN)).mean() < 4
    rgb, msg = bgm.save_background(_write(tmp_path / "tall.png", 600, 900))
    assert rgb is not None and "cut to fit" in msg
    bgm.remove_saved()
    assert bgm.load_saved() is None
    bgm.remove_saved()                      # removing twice is fine


def test_backdrop_puts_picture_behind_the_person():
    frame = np.full((360, 640, 3), 200, np.uint8)
    b = Backdrop(segmenter_factory=lambda: _left_half_person)
    assert b.apply(frame) is frame          # no picture chosen: nothing changes
    pic = np.zeros((720, 1280, 3), np.uint8)
    pic[:] = GREEN
    b.set_image(pic)
    out = b.apply(frame)
    assert out.shape == frame.shape and out.dtype == np.uint8
    assert np.abs(out[:, :250].astype(int) - 200).max() <= 2                    # person kept
    assert np.abs(out[:, 400:].astype(int) - np.array(GREEN)).max() <= 2        # room replaced
    b.set_image(None)
    assert b.apply(frame) is frame


def test_backdrop_that_cannot_start_never_breaks_the_call():
    def broken():
        raise RuntimeError("model missing")
    frame = np.full((360, 640, 3), 90, np.uint8)
    b = Backdrop(segmenter_factory=broken)
    b.set_image(np.zeros((360, 640, 3), np.uint8))
    assert b.apply(frame) is frame and "could not start" in b.error

    def fails(_):
        raise RuntimeError("bad frame")
    b = Backdrop(segmenter_factory=lambda: fails)
    b.set_image(np.zeros((360, 640, 3), np.uint8))
    assert b.apply(frame) is frame and "stopped" in b.error


def test_real_outline_model_keeps_person_and_swaps_room(face):
    img, _ = face
    frame = cover(img, 1280, 720)
    pic = np.zeros((720, 1280, 3), np.uint8)
    pic[:] = GREEN
    b = Backdrop()
    b.set_image(pic)
    t = time.perf_counter()
    for _ in range(5):
        out = b.apply(frame)
    ms = (time.perf_counter() - t) / 5 * 1000
    b.close()
    assert b.error is None
    corner = out[:60, :60].reshape(-1, 3).mean(0)
    assert corner[1] > 150 and corner[0] < 80, corner                 # room behind is now the picture
    eyes = slice(40, 140), slice(480, 640)                              # the face stays as it was
    assert np.abs(out[eyes].astype(int) - frame[eyes].astype(int)).mean() < 6
    assert ms < 80, ms                                                  # fast enough for a live call


def test_background_in_a_running_session_and_changed_live(face, monkeypatch):
    from mirrorcall import engines
    from tests.test_pipeline_ui import FakeCamera, TintSwap
    from mirrorcall.pipeline import Pipeline, PipelineConfig
    monkeypatch.setitem(engines.ENGINES, TintSwap.name, TintSwap)
    monkeypatch.setattr(bgm, "_mediapipe_segmenter", lambda: _left_half_person)
    img, lm = face
    pic = np.zeros((720, 1280, 3), np.uint8)
    pic[:] = GREEN
    cfg = PipelineConfig(fps=20, virtual_camera=False, background=pic)
    p = Pipeline(cfg, img, lm, engine_name=TintSwap.name, source_factory=lambda: FakeCamera(img))
    p.start()
    try:
        time.sleep(1.5)
        out, _, _ = p.latest()
        assert p.stats.error is None and p.stats.notice is None
        # the twin sits in the middle 720x720; its right half (the "room") is the chosen picture
        right = out[200:500, 760:960].reshape(-1, 3).mean(0)
        assert right[1] > 150 and right[2] < 120, right
        p.set_background(None)                                          # back to the real room, live
        time.sleep(1.0)
        out, _, _ = p.latest()
        right = out[200:500, 760:960].reshape(-1, 3).mean(0)
        assert right[2] > 200, right                                    # the tinted (blue) camera picture
    finally:
        p.stop()


def test_studio_page_sets_and_clears_background(tmp_path):
    from PySide6.QtWidgets import QApplication
    from mirrorcall.ui.pages import StudioPage
    from mirrorcall.ui.state import AppState
    QApplication.instance() or QApplication([])
    st = AppState()

    class FakePipe:
        bg = "unset"

        def set_background(self, rgb):
            self.bg = rgb
    page = StudioPage(st, lambda: None)
    st.pipeline = FakePipe()
    try:
        assert not page.bg_clear.isEnabled()
        page.load_background(str(_write(tmp_path / "small.png", 100, 100)))
        assert "too small" in page.bg_msg.text() and not st.settings.custom_background
        page.load_background(str(_write(tmp_path / "beach.png", 1280, 720)))
        assert st.settings.custom_background and page.bg_clear.isEnabled()
        assert st.pipeline.bg is not None and st.pipeline.bg.shape == (720, 1280, 3)
        assert st.background_image() is not None
        page.clear_background()
        assert not st.settings.custom_background and st.pipeline.bg is None
        assert st.background_image() is None and bgm.load_saved() is None
        # a setting that points to a lost file falls back to the real room
        st.settings.custom_background = True
        assert st.background_image() is None and not st.settings.custom_background
    finally:
        st.pipeline = None
        page.shutdown()
        page.close()


def test_old_settings_have_no_background():
    from mirrorcall.config import Settings
    assert Settings().custom_background is False
    assert Settings(custom_background=1).validated().custom_background is True


@pytest.mark.parametrize("w,h", [(1280, 720), (640, 360)])
def test_backdrop_works_at_every_call_size(w, h):
    frame = np.full((h, w, 3), 200, np.uint8)
    b = Backdrop(segmenter_factory=lambda: _left_half_person)
    b.set_image(np.zeros((1080, 1920, 3), np.uint8))
    assert b.apply(frame).shape == (h, w, 3)
