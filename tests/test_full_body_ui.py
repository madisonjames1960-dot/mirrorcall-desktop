"""Full body screens: guided recording window, Twin Studio section, Live Session switch."""
import time

import cv2
import numpy as np
import pytest

from mirrorcall import tracking
from mirrorcall.benchmark import sample_face

from test_full_body import _sway


class Cam:
    """A webcam that plays a video at about 30 pictures per second."""
    def __init__(self, frames):
        self.frames = [cv2.cvtColor(f, cv2.COLOR_RGB2BGR) for f in frames]
        self.i = 0

    def read(self):
        time.sleep(1 / 30)
        self.i += 1
        return True, self.frames[self.i % len(self.frames)]

    def release(self):
        pass


@pytest.fixture
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def _run(dlg, app, until, timeout=40):
    t = time.time()
    while not until() and time.time() - t < timeout:
        app.processEvents()
        time.sleep(0.02)


def test_record_sitting_video_end_to_end(app, monkeypatch):
    import mirrorcall.ui.bodyrecord as BR
    monkeypatch.setattr(BR, "COUNTDOWN_S", 0.5)
    saved = []
    dlg = BR.BodyRecordDialog("idle", lambda: Cam(_sway(sample_face(), 60)), saved.append)
    dlg.seconds = 6
    _run(dlg, app, lambda: dlg.feed.latest is not None)
    dlg.start()
    _run(dlg, app, lambda: dlg.state in ("closed", "ready") and (saved or dlg.problem))
    assert saved and saved[0].kind == "idle" and saved[0].seconds >= 5, dlg.problem
    assert "Saved" in dlg.msg.text()
    dlg.done(0)
    assert not dlg.feed._t.is_alive()                 # camera freed when the window closes


def test_record_problem_is_explained_and_retry_offered(app, monkeypatch):
    import mirrorcall.ui.bodyrecord as BR
    monkeypatch.setattr(BR, "COUNTDOWN_S", 0.2)
    blank = [np.full((480, 640, 3), 60, np.uint8)] * 10
    saved = []
    dlg = BR.BodyRecordDialog("idle", lambda: Cam(blank), saved.append)
    dlg.seconds = 6
    _run(dlg, app, lambda: dlg.feed.latest is not None)
    dlg.start()
    _run(dlg, app, lambda: dlg.start_btn.text() == "Try again")
    assert not saved and "face was not visible" in dlg.msg.text()
    assert dlg.start_btn.isEnabled()
    dlg.done(0)


def test_no_camera_message(app):
    import mirrorcall.ui.bodyrecord as BR
    dlg = BR.BodyRecordDialog("idle", lambda: None, lambda c: None)
    _run(dlg, app, lambda: "Camera not found" in dlg.msg.text(), timeout=5)
    assert "Camera not found" in dlg.msg.text() and not dlg.start_btn.isEnabled()
    dlg.done(0)


def test_studio_and_live_page_full_body(app, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    from mirrorcall.body import clips as C
    from mirrorcall.profiles import ConsentRecord
    from mirrorcall.ui.pages import LivePage, StudioPage
    from mirrorcall.ui.state import AppState
    shown = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: shown.append(a[2]))
    st = AppState()
    page = StudioPage(st, lambda: None)
    st.settings.active_profile = None
    page.list.setCurrentItem(None)
    page.record_body("idle")
    assert shown and "Create a twin first" in shown[-1]
    img = sample_face()
    pid = st.profiles.create("Me", img, tracking.detect_once(img), ConsentRecord("Me", "ok", time.time(), True, "t"))
    st.set_active(pid)
    page.refresh_list()
    page.refresh_body_status()
    assert "No body videos yet" in page.body_status.text()
    st.profiles.save_body_clip(pid, C.prepare("idle", _sway(img, 120), 20.0))
    page.refresh_list()
    page.refresh_body_status()
    assert "Recorded: sitting" in page.body_status.text()
    assert "full body" in page.list.item(page.list.count() - 1).text()
    live = LivePage(st, lambda: None)
    live.chk_body.setChecked(True)
    assert st.settings.full_body
    page.close()
    live.close()
