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
                               QScrollArea, QSpinBox, QTextBrowser, QVBoxLayout, QWidget)

from .. import APP_NAME, __version__, hardware
from ..audio import find_virtual_cable, list_devices
from ..engines import ENGINES
from ..paths import data_dir
from ..pipeline import list_cameras
from ..profiles import CONSENT_TEXT, ConsentRecord, check_photo
from .. import calls
from .. import fal_account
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
        frame, lay = page_frame("Dashboard", "Everything at a glance.")
        self.call = StartCall(st, self, lambda: self.refresh())
        top = QHBoxLayout()
        top.addWidget(self.call.button())
        top.addWidget(label("One click: twin on, invite link created and copied, host page opened.", "muted"))
        top.addStretch()
        lay.addLayout(top)
        grid = QGridLayout()
        grid.setSpacing(12)
        names = ["Digital twin", "Reference identity", "Camera", "Microphone / audio", "Voice", "Look",
                 "CPU", "Memory", "GPU", "Latency", "Virtual camera", "Connection"]
        self.cards = {n: Card(n) for n in names}
        for i, n in enumerate(names):
            grid.addWidget(self.cards[n], i // 3, i % 3)
        lay.addLayout(grid)
        lay.addWidget(label(st.hw.recommendation(), "muted"))
        lay.addStretch()
        QVBoxLayout(self).addWidget(frame)
        self.layout().setContentsMargins(0, 0, 0, 0)
        hardware.usage()  # prime cpu_percent
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(1000)
        self.refresh()

    def refresh(self):
        st, c = self.st, self.cards
        prof = st.active_profile()
        p = st.pipeline
        stats = p.stats if p else None
        if stats and st.session_running:
            c["Digital twin"].set(f"Live - {stats.fps:.0f} FPS", "good")
        else:
            c["Digital twin"].set("Ready" if prof else "Not created", "" if prof else "warn")
        c["Reference identity"].set(prof[3]["name"] if prof else "None selected", "" if prof else "warn")
        if stats and st.session_running:
            c["Camera"].set("Face tracked" if stats.face_found else "No face seen", "good" if stats.face_found else "warn")
        else:
            c["Camera"].set(f"Camera {st.settings.camera_index} (idle)")
        a = st.audio
        if a and a.running:
            c["Microphone / audio"].set(f"Routing to {st.settings.audio_out_device}", "good")
        elif a and a.error:
            c["Microphone / audio"].set(a.error, "bad")
        else:
            c["Microphone / audio"].set("Idle" if st.settings.audio_out_device else "No output device set", "")
        c["Voice"].set("Your own voice" + (" + noise gate" if st.settings.voice_processing else ""))
        name = (stats.engine if stats and st.session_running else "") or st.chosen_engine()
        eng = ENGINES.get(name)
        c["Look"].set(eng.title if eng else ("Holding last frame" if name == "hold" else "Not set up"),
                      "good" if eng else "warn")
        u = hardware.usage()
        c["CPU"].set(f"{u['cpu_percent']:.0f}%", "warn" if u["cpu_percent"] > 85 else "")
        c["Memory"].set(f"{u['ram_percent']:.0f}% (app {u['app_ram_mb']} MB)")
        c["GPU"].set(st.hw.gpu_text)
        c["Latency"].set(f"{stats.latency_ms:.0f} ms" if stats and st.session_running else "-")
        c["Virtual camera"].set(stats.vcam if stats else "off",
                                "good" if stats and stats.vcam.startswith("on") else "")
        c["Connection"].set("Calls via " + st.settings.call_server.replace("https://", "")
                            if calls.load_host_key() else "Calls not set up (Settings)")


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
        frame, lay = page_frame("Twin Studio", "Add the face photo your twin will show in calls.")

        # step 1 - photo
        g1 = QGroupBox("1. Your reference photo")
        l1 = QHBoxLayout(g1)
        self.photo_view = VideoView("No photo yet", 260, 260)
        self.photo_view.setMaximumWidth(320)
        right = QVBoxLayout()
        right.addWidget(label("Best results: front-facing, eyes open, mouth closed and relaxed, even light, "
                              "head and shoulders, at least 512 px.", "muted"))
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
        g2 = QGroupBox("2. Consent")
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
        g3 = QGroupBox("3. Live check (proves a real person is present)")
        l3 = QHBoxLayout(g3)
        self.cam_view = VideoView("Camera off", 260, 195)
        self.cam_view.setMaximumWidth(320)
        r3 = QVBoxLayout()
        self.live_btn = QPushButton("Start live check")
        self.live_btn.clicked.connect(self.start_live_check)
        self.live_msg = label("Press the button, then blink and smile.", "muted")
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
        g4 = QGroupBox("Your twins")
        l4 = QVBoxLayout(g4)
        self.list = QListWidget()
        self.list.setMaximumHeight(140)
        row = QHBoxLayout()
        use = QPushButton("Use selected")
        use.clicked.connect(self.use_selected)
        dele = QPushButton("Delete selected")
        dele.setObjectName("danger")
        dele.clicked.connect(self.delete_selected)
        row.addWidget(use)
        row.addWidget(dele)
        row.addStretch()
        l4.addWidget(self.list)
        l4.addLayout(row)
        lay.addWidget(g4)

        # skin (Face Swap)
        g6 = QGroupBox("Skin colour (Face Swap)")
        l6 = QVBoxLayout(g6)
        self.skin_box = QCheckBox("Match my neck, arms and hands to the skin colour of the face photo")
        self.skin_box.setChecked(bool(st.settings.skin_match))
        self.skin_box.toggled.connect(self.skin_changed)
        l6.addWidget(self.skin_box)
        l6.addWidget(label("Your real body and clothes stay as they are and move exactly as you move. "
                           "Changes apply to your next live session.", "muted"))
        lay.addWidget(g6)

        # background picture (both looks)
        g7 = QGroupBox("Background (optional)")
        l7 = QHBoxLayout(g7)
        self.bg_view = VideoView("Your real room", 260, 146)
        self.bg_view.setMaximumWidth(320)
        r7 = QVBoxLayout()
        r7.addWidget(label("Put a picture of your choice behind you, with Face Swap and Full Look. "
                           "It is done on this computer, so it costs nothing. Best: a wide (16:9) picture, "
                           "at least 1280 x 720. You can change it during a call.", "muted"))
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

    def skin_changed(self, on: bool):
        self.st.settings.skin_match = bool(on)
        self.st.settings.save()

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
        QMessageBox.information(self, APP_NAME, "Your twin is ready. Go to Live Session to start.")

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
                QMessageBox.information(self, APP_NAME, "Stop the live session before switching twins.")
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
        frame, lay = page_frame("Live Session", "Start your twin, then pick 'OBS Virtual Camera' and "
                                "'CABLE Output' in Zoom, Teams or Meet.")
        top = QHBoxLayout()
        self.start_btn = QPushButton("Start session")
        self.start_btn.setObjectName("primary")
        self.start_btn.clicked.connect(self.toggle)
        self.call = StartCall(st, self, on_change)
        top.addWidget(self.start_btn)
        top.addStretch()
        top.addWidget(self.call.button())
        lay.addLayout(top)

        videos = QHBoxLayout()
        self.twin_view = VideoView("Twin preview", 560, 315)
        col = QVBoxLayout()
        self.cam_view = VideoView("Camera", 240, 180)
        self.cam_view.setMaximumWidth(300)
        self.stats = label("", "muted")
        col.addWidget(label("Your camera (only you see this)", "muted"))
        col.addWidget(self.cam_view)
        col.addWidget(self.stats)
        col.addStretch()
        videos.addWidget(self.twin_view, 3)
        videos.addLayout(col, 1)
        lay.addLayout(videos)

        g = QGroupBox("Devices and options")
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
        self.chk_vcam = QCheckBox("Send to virtual camera (OBS)")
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
        lay.addWidget(label("Camera, devices, size and frame rate apply when you start a session.", "muted"))
        lay.addStretch()
        QVBoxLayout(self).addWidget(frame)
        self.layout().setContentsMargins(0, 0, 0, 0)

        for w in (self.cam_combo, self.mic_combo, self.out_combo, self.res_combo):
            w.currentIndexChanged.connect(self.save_options)
        self.fps_spin.valueChanged.connect(self.save_options)
        for c in (self.chk_voice, self.chk_vcam, self.chk_sync):
            c.toggled.connect(self.save_options)
        self._loading = False
        self._fal_job = None          # background read of the fal.ai balance during a Full Look session
        self._fal_next = 0.0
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
            self._fal_next = 0.0                  # read the fal.ai balance again as the session starts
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
    def _cloud_status(p) -> str:
        eng = getattr(p, "_engine", None)
        name = getattr(eng, "name", "")
        if name == "local_swap":
            s = eng.stats
            return (f"<br>Face Swap test: {s.get('updates_per_s', 0)} updates/s "
                    f"({s.get('swap_ms', 0)} ms each) - free laptop test, slower than the cloud")
        if name == "full_look":
            s = eng.stats
            used = s.get("billed_s", 0)
            return (f"<br>Full Look: {s.get('fps', 0)} pictures/s | used this session: {used // 60} min "
                    f"{used % 60} s (paid per second on your account)")
        st = getattr(eng, "stats", None) if name == "cloud_swap" else None
        if not st:
            return ""
        left = st.get("left_h")
        hours = f" | {left:.1f} hours left" if isinstance(left, (int, float)) else ""
        return f"<br>Cloud: {st.get('delay_ms', 0)} ms delay{hours}"

    FAL_RECHECK_S = 300

    def _fal_balance(self, p) -> str:
        """During Full Look on fal.ai: the balance (read at the start, then every 5 minutes), warned when low."""
        eng = getattr(p, "_engine", None)
        if getattr(eng, "name", "") != "full_look" or getattr(eng, "platform", "") != "fal":
            return ""
        if self._fal_job is not None and self._fal_job.done:
            self._fal_job = None
        now = time.time()
        if self._fal_job is None and now >= self._fal_next:
            self._fal_next = now + self.FAL_RECHECK_S
            from ..engines import full_look
            flk, bk = full_look.load_key(platform="fal"), fal_account.load_billing_key()
            if flk or bk:
                self._fal_job = fal_account.BackgroundCheck(flk, bk, with_usage=False)
        rep = fal_account.last_report
        if rep is None or rep.balance is None:
            return ""
        b = rep.balance
        mins = fal_account.full_look_minutes_left(b.amount)
        text = f"fal.ai balance: {fal_account.money(b.amount, b.currency)} (about {mins} min of Full Look)"
        if rep.empty:
            return f"<br><span style='color:#FF7B7B'>{text} - empty, add credit on fal.ai</span>"
        if rep.low:
            return f"<br><span style='color:#FFC66D'>{text} - running low</span>"
        return f"<br>{text}"

    def tick(self):
        p = self.st.pipeline
        self.start_btn.setText("Stop session" if self.st.session_running else "Start session")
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
            f"Status: {s.status}<br>FPS: {s.fps:.1f}<br>"
            f"Tracking {s.track_ms:.0f} ms  |  Twin {s.render_ms:.0f} ms<br>"
            f"Audio delay: {audio}<br>End-to-end: {s.latency_ms:.0f} ms<br>Virtual camera: {s.vcam}"
            + f"<br>Engine: {ENGINES[s.engine].title if s.engine in ENGINES else s.engine}"
            + self._cloud_status(p)
            + self._fal_balance(p)
            + (f"<br><span style='color:#FFC66D'>{s.notice}</span>" if s.notice else "")
            + (f"<br><span style='color:#FF7B7B'>{s.error}</span>" if s.error else ""))
        if s.status == "Error" and not p.running:
            self.start_btn.setText("Start session")


# ---------------------------------------------------------------- Settings
class SettingsPage(QWidget):
    def __init__(self, st: AppState, on_change):
        super().__init__()
        self.st = st
        self.on_change = on_change
        frame, lay = page_frame("Settings", "Privacy, looks, setup help and costs.")

        g1 = QGroupBox("Privacy and your data")
        l1 = QVBoxLayout(g1)
        l1.addWidget(label("Photos and twin data are encrypted on this computer and locked to your Windows "
                           "account. During a call, cloud Face Swap and Full Look send your camera video and "
                           "face photo to that service to make the picture. The laptop test sends nothing.",
                           "muted"))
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

        gl = QGroupBox("Your MirrorCall key")
        ll = QVBoxLayout(gl)
        ll.addWidget(label(self.licence_text(), "muted"))
        lay.addWidget(gl)

        g2 = QGroupBox("Looks")
        l2 = QVBoxLayout(g2)
        # only looks that are set up and proven to work are shown
        from .. import upgrades
        usable = upgrades.usable_engines(st.settings)
        for name in usable:
            cls = ENGINES[name]
            l2.addWidget(label(f"<b>{cls.title}</b> - {cls.description}<br>"
                               "<span style='color:#6EE7A8'>Ready</span>"))
        if not usable:
            l2.addWidget(label("No look is set up yet.", "warn"))
        l2.addWidget(label("Set up Face Swap and Full Look in <b>Upgrades</b> in the menu.", "muted"))
        lay.addWidget(g2)

        g4 = QGroupBox("Usage and costs")
        l4 = QVBoxLayout(g4)
        l4.addWidget(label("Face Swap test on this laptop: free.<br>"
                           "Face Swap on a cloud GPU: uses the hours on your access code.<br>"
                           "Full Look: paid per second to the platform you connect (Xmax, Decart or fal.ai), "
                           "on your own account. The Live Session page shows the time used. With fal.ai, Upgrades shows "
                           "your balance and what you spent.", "muted"))
        lay.addWidget(g4)

        gc = QGroupBox("Calls (Start call button)")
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
        lc.addWidget(label("The host key is saved encrypted on this computer and only sent to your call server.",
                           "muted"), 3, 1)
        lay.addWidget(gc)

        g5 = QGroupBox("One-time setup for video calls (free)")
        l5 = QVBoxLayout(g5)
        help_text = QTextBrowser()
        help_text.setOpenExternalLinks(True)
        help_text.setMinimumHeight(230)
        help_text.setHtml(
            "<style>a { color: #8FA8FF; }</style>"
            "<b>Video:</b> install <a href='https://obsproject.com'>OBS Studio</a> (free). Open it once. "
            "Then in Zoom/Teams/Meet choose the camera <b>OBS Virtual Camera</b>.<br><br>"
            "<b>Audio:</b> install <a href='https://vb-audio.com/Cable/'>VB-CABLE</a> (free for personal use). "
            "Restart your PC. In Live Session set <i>Send my voice to</i> = <b>CABLE Input</b>. In the call app "
            "set the microphone to <b>CABLE Output</b>.<br><br>"
            "<b>Lip sync:</b> keep 'Keep lips in sync with audio' on. If the mouth still looks early or late, "
            "change the fine-tune value below.<br><br>"
            "<b>Honesty:</b> a small tag in the corner of the video tells people they are seeing a digital twin. "
            "You can change its wording and corner below (for example 'Digital presenter' or 'Acme Virtual Host').")
        l5.addWidget(help_text)
        row2 = QHBoxLayout()
        row2.addWidget(label("Lip sync fine-tune (ms, + = delay video):"))
        self.delay = QSpinBox()
        self.delay.setRange(-200, 400)
        self.delay.setSingleStep(10)
        self.delay.setValue(st.settings.extra_video_delay_ms)
        self.delay.valueChanged.connect(self.delay_changed)
        row2.addWidget(self.delay)
        row2.addStretch()
        l5.addLayout(row2)
        row3 = QHBoxLayout()
        row3.addWidget(label("Video tag text:"))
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
        l6.addWidget(label(f"{APP_NAME} {__version__}. Open-source parts: MediaPipe (Apache 2.0), OpenCV "
                           "(Apache 2.0), PySide6/Qt (LGPL), NumPy/SciPy (BSD), cryptography (Apache/BSD), "
                           "sounddevice (MIT); OBS Studio (GPL-2.0, separate program). See LICENSES.md.", "muted"))
        lay.addWidget(g6)
        lay.addStretch()
        QVBoxLayout(self).addWidget(frame)
        self.layout().setContentsMargins(0, 0, 0, 0)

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
            return f"No working key. Computer code: <b>{code}</b>"
        who = f"Made for <b>{html.escape(lic.name)}</b>. " if lic.name else ""
        return (f"{who}Ends: <b>{lic.ends_text()}</b>. Key {html.escape(lic.key_id)}, "
                f"for this computer only ({code}).")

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
        from ..avatars import PROVIDERS
        from ..avatars.keys import AvatarState, wipe_all
        from ..avatars.testing import results_path
        state = AvatarState()
        kept = [PROVIDERS[p].title for p in PROVIDERS if state.remote_ids(p)]
        wipe_all()                                       # avatar engine keys, consents and choices
        results_path().unlink(missing_ok=True)
        self.on_change()
        msg = f"Deleted {n} twin(s)."
        if kept:
            msg += (" Avatars made at " + ", ".join(kept) + " are still kept there: delete them in your "
                    "account on their website.")
        QMessageBox.information(self, APP_NAME, msg)
