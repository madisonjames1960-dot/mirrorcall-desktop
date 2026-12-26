"""The four main screens: Dashboard, Twin Studio, Live Session, Settings."""
from __future__ import annotations

import html
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QGridLayout, QGroupBox, QHBoxLayout,
                               QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QPushButton,
                               QScrollArea, QSpinBox, QVBoxLayout, QWidget)

from .. import APP_NAME, __version__
from ..audio import find_virtual_cable, list_devices
from ..paths import data_dir
from ..pipeline import list_cameras
from ..profiles import CONSENT_TEXT, ConsentRecord, check_photo
from .. import calls, upgrades
from .startcall import StartCall
from .state import AppState, CameraCheck
from .widgets import Card, VideoView, label


def page_frame(title: str, subtitle: str = ""):
    outer = QWidget()
    outer.setObjectName("page")
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    inner = QWidget()
    inner.setObjectName("page")
    lay = QVBoxLayout(inner)
    lay.setContentsMargins(28, 24, 28, 24)
    lay.setSpacing(14)
    lay.addWidget(label(title, "h1"))
    if subtitle:
        lay.addWidget(label(subtitle, "muted"))
    scroll.setWidget(inner)
    o = QVBoxLayout(outer)
    o.setContentsMargins(0, 0, 0, 0)
    o.addWidget(scroll)
    return outer, lay


# ---------------------------------------------------------------- Dashboard
class DashboardPage(QWidget):
    def __init__(self, st: AppState):
        super().__init__()
        self.st = st
        frame, lay = page_frame("Dashboard")
        self.call = StartCall(st, self, lambda: self.refresh())
        top = QHBoxLayout()
        top.addWidget(self.call.button())
        top.addWidget(label("Starts your twin and copies a call link.", "muted"))
        top.addStretch()
        lay.addLayout(top)
        grid = QGridLayout()
        grid.setSpacing(12)
        names = ["Twin", "Photo", "Full Look", "Camera", "Audio", "Virtual camera"]
        self.cards = {n: Card(n) for n in names}
        for i, n in enumerate(names):
            grid.addWidget(self.cards[n], i // 3, i % 3)
        lay.addLayout(grid)
        lay.addStretch()
        QVBoxLayout(self).addWidget(frame)
        self.layout().setContentsMargins(0, 0, 0, 0)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(1000)
        self.refresh()

    def refresh(self):
        st, c = self.st, self.cards
        prof = st.active_profile()
        p = st.pipeline
        stats = p.stats if p else None
        live = bool(stats and st.session_running)
        c["Twin"].set(f"Live - {stats.fps:.0f} pictures/s" if live else ("Ready" if prof else "No photo yet"),
                      "good" if live else ("" if prof else "warn"))
        c["Photo"].set(prof[3]["name"] if prof else "Add one in Twin Studio", "" if prof else "warn")
        problem = upgrades.full_look_problem(st.settings)
        c["Full Look"].set("Ready" if not problem else "Not set up", "good" if not problem else "warn")
        c["Camera"].set(f"Camera {st.settings.camera_index}" + ("" if live else " (off)"))
        a = st.audio
        if a and a.running:
            c["Audio"].set("On", "good")
        elif a and a.error:
            c["Audio"].set(a.error, "bad")
        else:
            c["Audio"].set("Off" if st.settings.audio_out_device else "Not set", "")
        c["Virtual camera"].set(stats.vcam if stats else "off",
                                "good" if stats and stats.vcam.startswith("on") else "")


# ---------------------------------------------------------------- Twin Studio
class StudioPage(QWidget):
    def __init__(self, st: AppState, on_change):
        super().__init__()
        self.st = st
        self.on_change = on_change
        self.photo = None
        self.photo_check = None
        self.camcheck = None
        self.live_passed = False
        frame, lay = page_frame("Twin Studio", "The photo your twin shows in calls.")
        self._lay = lay

        # step 1 - photo
        g1 = QGroupBox("Add a new photo: 1. Photo")
        l1 = QHBoxLayout(g1)
        self.photo_view = VideoView("No photo yet", 260, 260)
        self.photo_view.setMaximumWidth(320)
        right = QVBoxLayout()
        right.addWidget(label("Face the camera, good light, head and shoulders.", "muted"))
        b = QPushButton("Choose photo...")
        b.clicked.connect(self.choose_photo)
        right.addWidget(b)
        self.photo_msgs = label("", "muted")
        right.addWidget(self.photo_msgs)
        right.addStretch()
        l1.addWidget(self.photo_view)
        l1.addLayout(right)
        lay.addWidget(g1)

        # step 2 - consent
        g2 = QGroupBox("2. Agree")
        l2 = QVBoxLayout(g2)
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("Your full name")
        self.twin_name = QLineEdit()
        self.twin_name.setPlaceholderText("Twin name (e.g. 'Work look')")
        self.consent_box = QCheckBox("I agree:")
        crow = QHBoxLayout()
        crow.addWidget(self.consent_box, 0, Qt.AlignmentFlag.AlignTop)
        crow.addWidget(label(CONSENT_TEXT), 1)
        l2.addWidget(self.name_edit)
        l2.addWidget(self.twin_name)
        l2.addLayout(crow)
        lay.addWidget(g2)

        # step 3 - live check
        g3 = QGroupBox("3. Live check")
        l3 = QHBoxLayout(g3)
        self.cam_view = VideoView("Camera off", 260, 195)
        self.cam_view.setMaximumWidth(320)
        r3 = QVBoxLayout()
        self.live_btn = QPushButton("Start")
        self.live_btn.clicked.connect(self.start_live_check)
        self.live_msg = label("Press Start, then blink and smile.", "muted")
        r3.addWidget(self.live_btn)
        r3.addWidget(self.live_msg)
        r3.addStretch()
        l3.addWidget(self.cam_view)
        l3.addLayout(r3)
        lay.addWidget(g3)

        self.create_btn = QPushButton("Create my twin")
        self.create_btn.setObjectName("primary")
        self.create_btn.clicked.connect(self.create_twin)
        lay.addWidget(self.create_btn)

        # saved twins
        g4 = QGroupBox("Photo in use (click one to use it)")
        l4 = QVBoxLayout(g4)
        self.list = QListWidget()
        self.list.setMaximumHeight(140)
        row = QHBoxLayout()
        dele = QPushButton("Delete")
        dele.setObjectName("danger")
        dele.clicked.connect(self.delete_selected)
        row.addWidget(dele)
        row.addStretch()
        l4.addWidget(self.list)
        l4.addLayout(row)
        lay.insertWidget(2, g4)                     # at the top, under the title
        self.list.itemClicked.connect(lambda _it: self.use_selected())



        # background picture
        g7 = QGroupBox("Background (optional)")
        l7 = QHBoxLayout(g7)
        self.bg_view = VideoView("Your real room", 260, 146)
        self.bg_view.setMaximumWidth(320)
        r7 = QVBoxLayout()
        r7.addWidget(label("A picture behind you. Free. Best: wide, at least 1280 x 720.", "muted"))
        brow = QHBoxLayout()
        bg_pick = QPushButton("Choose background...")
        bg_pick.clicked.connect(self.choose_background)
        self.bg_clear = QPushButton("Use my real room")
        self.bg_clear.clicked.connect(self.clear_background)
        brow.addWidget(bg_pick)
        brow.addWidget(self.bg_clear)
        brow.addStretch()
        r7.addLayout(brow)
        self.bg_msg = label("", "muted")
        r7.addWidget(self.bg_msg)
        r7.addStretch()
        l7.addWidget(self.bg_view)
        l7.addLayout(r7)
        lay.addWidget(g7)
        self.show_background(st.background_image())

        lay.addStretch()
        QVBoxLayout(self).addWidget(frame)
        self.layout().setContentsMargins(0, 0, 0, 0)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(50)
        self.refresh_list()
        self.update_create_enabled()
        self.name_edit.textChanged.connect(self.update_create_enabled)
        self.consent_box.toggled.connect(self.update_create_enabled)

    def choose_background(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose your background", str(Path.home()),
                                              "Images (*.jpg *.jpeg *.png *.bmp *.webp)")
        if path:
            self.load_background(path)

    def load_background(self, path: str):
        from ..background import save_background
        rgb, msg = save_background(path)
        if rgb is None:
            self.bg_msg.setText(f"<span style='color:#FF7B7B'>{msg}</span>")
            return
        self.st.settings.custom_background = True
        self.st.settings.save()
        if self.st.pipeline:
            self.st.pipeline.set_background(rgb)     # changes at once in a running call
        self.show_background(rgb)
        self.bg_msg.setText(f"<span style='color:#6EE7A8'>{msg}</span>")

    def clear_background(self):
        from ..background import remove_saved
        remove_saved()
        self.st.settings.custom_background = False
        self.st.settings.save()
        if self.st.pipeline:
            self.st.pipeline.set_background(None)
        self.show_background(None)
        self.bg_msg.setText("Your real room will show behind you.")

    def show_background(self, rgb):
        if rgb is None:
            self.bg_view.clear_frame()
        else:
            self.bg_view.show_frame(rgb)
        self.bg_clear.setEnabled(rgb is not None)

    def choose_photo(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose your photo", str(Path.home()),
                                              "Images (*.jpg *.jpeg *.png *.bmp *.webp)")
        if not path:
            return
        self.load_photo(path)

    def load_photo(self, path: str):
        data = np.fromfile(path, np.uint8)  # works with non-ASCII Windows paths
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if bgr is None:
            self.photo_msgs.setText("Could not open this image file.")
            return
        h, w = bgr.shape[:2]
        if max(h, w) > 1600:  # keep files small; the engine works at <= 640 px anyway
            s = 1600 / max(h, w)
            bgr = cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        chk = check_photo(rgb)
        self.photo, self.photo_check = rgb, chk
        view = rgb.copy()
        if chk.landmarks is not None:
            for x, y, _ in chk.landmarks[::3]:
                cv2.circle(view, (int(x), int(y)), max(1, w // 400), (90, 220, 255), -1)
        self.photo_view.show_frame(view)
        msgs = [("bad", p) for p in chk.problems] + [("warn", w_) for w_ in chk.warnings]
        if chk.ok and not chk.warnings:
            msgs = [("good", "Photo looks good.")]
        colors = {"bad": "#FF7B7B", "warn": "#FFC66D", "good": "#6EE7A8"}
        self.photo_msgs.setText("<br>".join(f"<span style='color:{colors[k]}'>• {m}</span>" for k, m in msgs))
        self.update_create_enabled()

    def start_live_check(self):
        if self.st.session_running:
            QMessageBox.information(self, APP_NAME, "Stop the live session first (the camera is in use).")
            return
        if self.camcheck:
            self.camcheck.stop()
        self.live_passed = False
        self.camcheck = CameraCheck(self.st.settings.camera_index)
        self.camcheck.start()
        self.live_btn.setText("Restart live check")

    def tick(self):
        c = self.camcheck
        if not c:
            return
        if c.error:
            self.live_msg.setText(c.error)
            self.camcheck = None
            return
        if c.frame is not None:
            self.cam_view.show_frame(c.frame)
        self.live_msg.setText(c.check.instruction())
        if c.check.passed and not self.live_passed:
            self.live_passed = True
            self.live_msg.setStyleSheet("color:#6EE7A8;")
            self.update_create_enabled()
        if c.check.passed or c.check.timed_out:
            c.stop()
            self.camcheck = None

    def update_create_enabled(self):
        ok = (self.photo_check is not None and self.photo_check.ok and self.live_passed
              and self.consent_box.isChecked() and len(self.name_edit.text().strip()) >= 2)
        self.create_btn.setEnabled(ok)

    def create_twin(self):
        consent = ConsentRecord(full_name=self.name_edit.text().strip(), statement=CONSENT_TEXT,
                                accepted_at=time.time(), live_check_passed=self.live_passed,
                                app_version=__version__)
        name = self.twin_name.text().strip() or self.name_edit.text().strip()
        try:
            pid = self.st.profiles.create(name, self.photo, self.photo_check.landmarks, consent)
        except Exception as e:
            QMessageBox.warning(self, APP_NAME, f"Could not create twin: {e}")
            return
        self.st.set_active(pid)
        self.refresh_list()
        self.on_change()
        QMessageBox.information(self, APP_NAME, "Your new photo is ready and in use. Go to Live Session to start.")

    def refresh_list(self):
        self.list.clear()
        active = self.st.settings.active_profile
        for p in self.st.profiles.list():
            it = QListWidgetItem(("● " if p.id == active else "   ") + p.name + "   "
                                 + time.strftime("%Y-%m-%d", time.localtime(p.created_at)))
            it.setData(Qt.ItemDataRole.UserRole, p.id)
            self.list.addItem(it)

    def _selected(self):
        it = self.list.currentItem()
        return it.data(Qt.ItemDataRole.UserRole) if it else None

    def use_selected(self):
        pid = self._selected()
        if pid:
            if self.st.session_running:
                QMessageBox.information(self, APP_NAME, "Stop the live session before changing the photo.")
                self.refresh_list()
                return
            self.st.set_active(pid)
            self.refresh_list()
            self.on_change()

    def delete_selected(self):
        pid = self._selected()
        if not pid:
            return
        if QMessageBox.question(self, APP_NAME, "Delete this twin and its photo permanently?") != \
                QMessageBox.StandardButton.Yes:
            return
        if self.st.settings.active_profile == pid:
            self.st.stop_session()
            self.st.set_active(None)
        self.st.profiles.delete(pid)
        self.refresh_list()
        self.on_change()

    def shutdown(self):
        if self.camcheck:
            self.camcheck.stop()


# ---------------------------------------------------------------- Live Session
class LivePage(QWidget):
    def __init__(self, st: AppState, on_change):
        super().__init__()
        self.st = st
        self.on_change = on_change
        frame, lay = page_frame("Live Session", "In your call app, pick 'MirrorCall Camera' as the camera.")
        top = QHBoxLayout()
        self.start_btn = QPushButton("Start session")
        self.start_btn.setObjectName("primary")
        self.start_btn.clicked.connect(self.toggle)
        self.call = StartCall(st, self, on_change)
        top.addWidget(self.start_btn)
        self.photo_lbl = label("", "muted")       # which twin photo the session uses
        top.addWidget(self.photo_lbl)
        top.addStretch()
        top.addWidget(self.call.button())
        lay.addLayout(top)

        videos = QHBoxLayout()
        self.twin_view = VideoView("Twin preview", 560, 315)
        col = QVBoxLayout()
        self.cam_view = VideoView("Camera", 240, 180)
        self.cam_view.setMaximumWidth(300)
        self.stats = label("", "muted")
        col.addWidget(label("Your camera (only you see it)", "muted"))
        col.addWidget(self.cam_view)
        col.addWidget(self.stats)
        col.addStretch()
        videos.addWidget(self.twin_view, 3)
        videos.addLayout(col, 1)
        lay.addLayout(videos)

        g = QGroupBox("Devices")
        gl = QGridLayout(g)
        s = st.settings
        self.cam_combo = QComboBox()
        self.mic_combo = QComboBox()
        self.out_combo = QComboBox()
        refresh = QPushButton("Refresh devices")
        refresh.clicked.connect(self.refresh_devices)
        self.res_combo = QComboBox()
        for w, h in [(640, 360), (960, 540), (1280, 720)]:
            self.res_combo.addItem(f"{w} x {h}", (w, h))
        self.res_combo.setCurrentIndex([(640, 360), (960, 540), (1280, 720)].index((s.output_width, s.output_height)))
        self.fps_spin = QSpinBox()
        self.fps_spin.setRange(10, 30)
        self.fps_spin.setValue(s.fps)
        self.chk_voice = QCheckBox("Clean up voice (noise gate)")
        self.chk_voice.setChecked(s.voice_processing)
        self.chk_vcam = QCheckBox("Send to MirrorCall Camera")
        self.chk_vcam.setChecked(s.virtual_camera)
        self.chk_sync = QCheckBox("Keep lips in sync with audio")
        self.chk_sync.setChecked(s.av_sync)
        rows = [("Camera", self.cam_combo), ("Microphone", self.mic_combo),
                ("Send my voice to", self.out_combo), ("Output size", self.res_combo),
                ("Frame rate", self.fps_spin)]
        for i, (n, w) in enumerate(rows):
            gl.addWidget(label(n), i, 0)
            gl.addWidget(w, i, 1)
        gl.addWidget(refresh, 0, 2)
        for i, c in enumerate([self.chk_voice, self.chk_vcam, self.chk_sync]):
            gl.addWidget(c, i + 1, 2)
        lay.addWidget(g)
        lay.addStretch()
        QVBoxLayout(self).addWidget(frame)
        self.layout().setContentsMargins(0, 0, 0, 0)

        for w in (self.cam_combo, self.mic_combo, self.out_combo, self.res_combo):
            w.currentIndexChanged.connect(self.save_options)
        self.fps_spin.valueChanged.connect(self.save_options)
        for c in (self.chk_voice, self.chk_vcam, self.chk_sync):
            c.toggled.connect(self.save_options)
        self._loading = False
        self.refresh_devices()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(40)

    def refresh_devices(self):
        self._loading = True
        s = self.st.settings
        self.cam_combo.clear()
        cams = list_cameras() if not self.st.session_running else [s.camera_index]
        for i in cams or [0]:
            self.cam_combo.addItem(f"Camera {i}", i)
        idx = self.cam_combo.findData(s.camera_index)
        self.cam_combo.setCurrentIndex(max(0, idx))
        self.mic_combo.clear()
        self.mic_combo.addItem("System default", None)
        for n in list_devices("input"):
            self.mic_combo.addItem(n, n)
        self.mic_combo.setCurrentIndex(max(0, self.mic_combo.findData(s.mic_device)))
        self.out_combo.clear()
        self.out_combo.addItem("Don't route audio (use your mic directly in the call app)", None)
        for n in list_devices("output"):
            self.out_combo.addItem(n, n)
        if s.audio_out_device is None and find_virtual_cable():
            s.audio_out_device = find_virtual_cable()
        self.out_combo.setCurrentIndex(max(0, self.out_combo.findData(s.audio_out_device)))
        self._loading = False

    def save_options(self):
        if self._loading:
            return
        s = self.st.settings
        s.camera_index = self.cam_combo.currentData() or 0
        s.mic_device = self.mic_combo.currentData()
        s.audio_out_device = self.out_combo.currentData()
        s.output_width, s.output_height = self.res_combo.currentData()
        s.fps = self.fps_spin.value()
        s.voice_processing = self.chk_voice.isChecked()
        s.virtual_camera = self.chk_vcam.isChecked()
        s.av_sync = self.chk_sync.isChecked()
        s.save()
        if self.st.audio:
            self.st.audio.processing = s.voice_processing

    def toggle(self):
        if self.st.session_running:
            self.st.stop_session()
            self.start_btn.setText("Start session")
            self.twin_view.clear_frame()
            self.cam_view.clear_frame()
        else:
            msg = self.st.start_session()
            if self.st.pipeline is None:
                QMessageBox.warning(self, APP_NAME, msg or "Could not start.")
                return
            if msg:
                QMessageBox.warning(self, APP_NAME, f"Video started, but audio did not: {msg}\n"
                                    "The call app can still use your microphone directly.")

            self.start_btn.setText("Stop session")
        self.on_change()

    @staticmethod
    def _full_look_status(p) -> str:
        eng = getattr(p, "_engine", None)
        if getattr(eng, "name", "") != "full_look":
            return ""
        s = eng.stats
        used = s.get("billed_s", 0)
        out = f"<br>Time used: {used // 60} min {used % 60} s"
        if "minutes_left_s" in s:
            from ..account import minutes_text
            out += f"<br>Minutes left: {minutes_text(s['minutes_left_s'])}"
        return out

    def tick(self):
        p = self.st.pipeline
        self.start_btn.setText("Stop session" if self.st.session_running else "Start session")
        prof = self.st.active_profile()
        txt = f"Photo: {prof[3]['name']}" if prof else "No photo yet - add one in Twin Studio"
        if self.photo_lbl.text() != txt:
            self.photo_lbl.setText(txt)
        if not p:
            return
        out, cam, lm = p.latest()
        if out is not None:
            self.twin_view.show_frame(out)
        if cam is not None:
            view = cv2.flip(cam, 1)
            self.cam_view.show_frame(view)
        s = p.stats
        a = self.st.audio
        audio = f"{a.latency_s * 1000:.0f} ms" if a and a.running else ("error" if a and a.error else "not routed")
        self.stats.setText(
            f"Status: {s.status}<br>Speed: {s.fps:.0f} pictures/s<br>Delay: {s.latency_ms:.0f} ms<br>"
            f"Audio: {audio}<br>Virtual camera: {s.vcam}"
            + self._full_look_status(p)
            + (f"<br><span style='color:#FFC66D'>{s.notice}</span>" if s.notice else "")
            + (f"<br><span style='color:#FF7B7B'>{s.error}</span>" if s.error else ""))
        if s.status == "Error" and not p.running:
            self.start_btn.setText("Start session")


# ---------------------------------------------------------------- Settings
def _remove_old_parts_data() -> None:
    """Files left by parts removed in 0.6.0 (AI avatar engines, fal.ai, cloud Face Swap)."""
    import shutil
    from ..secure_store import secure_delete
    root = data_dir()
    shutil.rmtree(root / "avatar_engines", ignore_errors=True)
    for name in ("fal_billing_key.bin", "cloud_face_code.enc"):
        p = root / name
        if p.exists():
            try:
                secure_delete(p)
            except Exception:
                p.unlink(missing_ok=True)


class SettingsPage(QWidget):
    def __init__(self, st: AppState, on_change):
        super().__init__()
        self.st = st
        self.on_change = on_change
        frame, lay = page_frame("Settings")

        g1 = QGroupBox("Privacy and your data")
        l1 = QVBoxLayout(g1)
        l1.addWidget(label("Your photos are encrypted on this computer. During a call, your camera video and "
                           "photo go to Xmax or Decart to make the picture.", "muted"))
        row = QHBoxLayout()
        exp = QPushButton("Export active twin...")
        exp.clicked.connect(self.export)
        opn = QPushButton("Open data folder")
        opn.clicked.connect(lambda: self.open_path(data_dir()))
        wipe = QPushButton("Delete ALL my data")
        wipe.setObjectName("danger")
        wipe.clicked.connect(self.wipe)
        for b in (exp, opn, wipe):
            row.addWidget(b)
        row.addStretch()
        l1.addLayout(row)
        lay.addWidget(g1)

        gl = QGroupBox("Your MirrorCall account and key")
        ll = QVBoxLayout(gl)
        self.account_lbl = label(self.account_text(), "muted")
        self.account_lbl.setWordWrap(True)
        ll.addWidget(self.account_lbl)
        arow = QHBoxLayout()
        self.account_btn = QPushButton()
        self.account_btn.clicked.connect(self.account_clicked)
        self.minutes_btn = QPushButton("Check my minutes")
        self.minutes_btn.clicked.connect(self.check_minutes)
        arow.addWidget(self.account_btn)
        arow.addWidget(self.minutes_btn)
        arow.addStretch()
        ll.addLayout(arow)
        ll.addWidget(label(self.licence_text(), "muted"))
        lay.addWidget(gl)
        self._refresh_account()

        gc = QGroupBox("Calls")
        lc = QGridLayout(gc)
        self.server_edit = QLineEdit(st.settings.call_server)
        self.server_edit.setPlaceholderText("https://mirrorcall.site")
        self.key_edit = QLineEdit()
        self.key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.key_edit.setPlaceholderText("saved ✓ (type to replace)" if calls.load_host_key() else "paste your host key")
        save_calls = QPushButton("Save")
        save_calls.clicked.connect(self.save_calls)
        forget = QPushButton("Forget key")
        forget.clicked.connect(self.forget_key)
        lc.addWidget(label("Call server"), 0, 0)
        lc.addWidget(self.server_edit, 0, 1)
        lc.addWidget(label("Host key"), 1, 0)
        lc.addWidget(self.key_edit, 1, 1)
        brow = QHBoxLayout()
        brow.addWidget(save_calls)
        brow.addWidget(forget)
        brow.addStretch()
        lc.addLayout(brow, 2, 1)
        lay.addWidget(gc)

        g5 = QGroupBox("Video calls")
        l5 = QVBoxLayout(g5)
        help_text = label(
            "<b>Camera:</b> in Zoom, Teams, Meet or WhatsApp pick <b>MirrorCall Camera</b>.<br>"
            "<b>Voice (optional):</b> install <a style='color:#8FA8FF' href='https://vb-audio.com/Cable/'>VB-CABLE</a>, "
            "set <i>Send my voice to</i> = <b>CABLE Input</b> in Live Session, and pick <b>CABLE Output</b> as the "
            "microphone in the call app.<br>"
            "<b>Tag:</b> a small tag in the corner says it is a digital twin. Change its words below.")
        help_text.setOpenExternalLinks(True)
        l5.addWidget(help_text)
        row2 = QHBoxLayout()
        row2.addWidget(label("Lip sync (ms):"))
        self.delay = QSpinBox()
        self.delay.setRange(-200, 400)
        self.delay.setSingleStep(10)
        self.delay.setValue(st.settings.extra_video_delay_ms)
        self.delay.valueChanged.connect(self.delay_changed)
        row2.addWidget(self.delay)
        row2.addStretch()
        l5.addLayout(row2)
        row3 = QHBoxLayout()
        row3.addWidget(label("Tag:"))
        self.tag_edit = QLineEdit(st.settings.disclosure_text)
        self.tag_edit.setMaxLength(32)
        self.tag_edit.setPlaceholderText("Digital twin")
        self.tag_edit.editingFinished.connect(self.tag_changed)
        row3.addWidget(self.tag_edit, 1)
        row3.addWidget(label("Corner:"))
        from ..compositor import CORNERS, clean_corner
        self.corner_box = QComboBox()
        for cid, cname in CORNERS.items():
            self.corner_box.addItem(cname, cid)
        self.corner_box.setCurrentIndex(self.corner_box.findData(clean_corner(st.settings.disclosure_corner)))
        self.corner_box.currentIndexChanged.connect(self.corner_changed)
        row3.addWidget(self.corner_box)
        l5.addLayout(row3)
        lay.addWidget(g5)

        g6 = QGroupBox("About")
        l6 = QVBoxLayout(g6)
        l6.addWidget(label(f"{APP_NAME} {__version__}. Open-source licences: see LICENSES.md.", "muted"))
        urow = QHBoxLayout()
        self.update_btn = QPushButton("Check for updates")
        urow.addWidget(self.update_btn)
        self.update_lbl = label("")
        urow.addWidget(self.update_lbl, 1)
        l6.addLayout(urow)
        lay.addWidget(g6)
        lay.addStretch()
        QVBoxLayout(self).addWidget(frame)
        self.layout().setContentsMargins(0, 0, 0, 0)

    def attach_updates(self, bar) -> None:
        self.update_btn.clicked.connect(lambda: bar.check(quiet=False))
        bar.listeners.append(self.update_lbl.setText)

    def delay_changed(self, v):
        self.st.settings.extra_video_delay_ms = int(v)
        self.st.settings.save()
        if self.st.pipeline:
            self.st.pipeline.cfg.extra_video_delay_ms = int(v)

    @staticmethod
    def licence_text() -> str:
        from .. import licence
        code = licence.computer_code()
        try:
            lic = licence.current()
        except licence.LicenceError:
            return f"No working key (not needed if you sign in above). Computer code: <b>{code}</b>"
        who = f"Made for <b>{html.escape(lic.name)}</b>. " if lic.name else ""
        return (f"{who}Ends: <b>{lic.ends_text()}</b>. Key {html.escape(lic.key_id)}, "
                f"for this computer only ({code}).")

    @staticmethod
    def account_text() -> str:
        from .. import account
        u = account.cached_user()
        if not account.signed_in() or u is None:
            return "Not signed in. Sign in with your mirrorcall.site account to use your minutes for Full Look."
        state = {"approved": "approved", "pending": "waiting for the owner's approval",
                 "blocked": "paused by the owner"}.get(u.status, u.status)
        return (f"Signed in as <b>{html.escape(u.name or u.email)}</b> ({html.escape(u.email)}), {state}. "
                f"Minutes: <b>{account.minutes_text(u.balance_seconds)}</b> (when last checked).")

    def _refresh_account(self):
        from .. import account
        on = account.signed_in()
        self.account_btn.setText("Sign out" if on else "Sign in with my MirrorCall account")
        self.minutes_btn.setVisible(on)
        self.account_lbl.setText(self.account_text())

    def account_clicked(self):
        from .. import account
        if account.signed_in():
            if QMessageBox.question(self, APP_NAME, "Sign out of your MirrorCall account on this computer?") != \
                    QMessageBox.StandardButton.Yes:
                return
            account.sign_out()
            self._refresh_account()
            self.on_change()
            QMessageBox.information(self, APP_NAME, "Signed out. Without a MirrorCall key, MirrorCall asks you "
                                    "to sign in the next time it opens.")
            return
        from .activate import SignInBox
        from PySide6.QtWidgets import QDialog
        dlg = QDialog(self)
        dlg.setWindowTitle("Sign in")
        dlg.setMinimumWidth(420)
        v = QVBoxLayout(dlg)
        v.addWidget(label("Sign in with your MirrorCall account", "h2"))
        v.addWidget(SignInBox(lambda u: dlg.accept(), dlg))
        dlg.exec()
        self._refresh_account()
        self.on_change()

    def check_minutes(self):
        from .. import account
        try:
            account.me()
        except account.AccountError as e:
            QMessageBox.warning(self, APP_NAME, str(e))
        self._refresh_account()
        self.on_change()

    def save_calls(self):
        try:
            self.st.settings.call_server = calls.clean_server(self.server_edit.text())
            self.server_edit.setText(self.st.settings.call_server)
            if self.key_edit.text().strip():
                calls.save_host_key(self.key_edit.text())
                self.key_edit.clear()
                self.key_edit.setPlaceholderText("saved ✓ (type to replace)")
        except calls.CallError as e:
            QMessageBox.warning(self, APP_NAME, str(e))
            return
        self.st.settings.save()
        self.on_change()
        QMessageBox.information(self, APP_NAME, "Saved.")

    def forget_key(self):
        calls.forget_host_key()
        self.key_edit.setPlaceholderText("paste your host key")
        self.on_change()

    def tag_changed(self):
        from ..compositor import clean_tag
        text = clean_tag(self.tag_edit.text())
        self.tag_edit.setText(text)
        self.st.settings.disclosure_text = text
        self.st.settings.save()
        if self.st.pipeline:
            self.st.pipeline.cfg.disclosure_text = text

    def corner_changed(self, i: int):
        from ..compositor import clean_corner
        corner = clean_corner(self.corner_box.itemData(i))
        self.st.settings.disclosure_corner = corner
        self.st.settings.save()
        if self.st.pipeline:
            self.st.pipeline.cfg.disclosure_corner = corner      # moves at once in a running call

    @staticmethod
    def open_path(p: Path):
        if sys.platform == "win32":
            os.startfile(str(p))  # type: ignore[attr-defined]
        else:
            subprocess.Popen(["xdg-open", str(p)])

    def export(self):
        pid = self.st.settings.active_profile
        if not pid:
            QMessageBox.information(self, APP_NAME, "No active twin to export.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export twin", str(Path.home() / "mirrorcall_twin.zip"),
                                              "Zip (*.zip)")
        if path:
            self.st.profiles.export(pid, Path(path))
            QMessageBox.information(self, APP_NAME, "Exported. Note: this file is NOT encrypted - keep it safe.")

    def wipe(self):
        if QMessageBox.question(self, APP_NAME, "Delete all twins, photos and settings permanently?") != \
                QMessageBox.StandardButton.Yes:
            return
        self.st.stop_session()
        n = self.st.profiles.delete_all()
        self.st.set_active(None)
        from ..background import remove_saved
        remove_saved()
        self.st.settings.custom_background = False
        self.st.settings.save()
        bench = data_dir() / "benchmark.json"  # left by older versions
        if bench.exists():
            bench.unlink()
        _remove_old_parts_data()                         # keys of parts removed in 0.6.0
        self.on_change()
        msg = f"Deleted {n} twin(s)."
        QMessageBox.information(self, APP_NAME, msg)
