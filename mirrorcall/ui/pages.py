"""The four main screens: Dashboard, Twin Studio, Live Session, Settings."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QGridLayout, QGroupBox, QHBoxLayout, QInputDialog,
                               QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QPushButton,
                               QScrollArea, QSlider, QSpinBox, QTextBrowser, QVBoxLayout, QWidget)

from .. import APP_NAME, __version__, hardware
from ..audio import find_virtual_cable, list_devices
from ..engines import ENGINES
from ..paths import data_dir
from ..pipeline import list_cameras, open_camera
from ..profiles import CONSENT_TEXT, MAX_SIDE_PHOTOS, ConsentRecord, check_photo, check_side_photo
from .. import calls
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


def slider(lo, hi, value, scale=100):
    s = QSlider(Qt.Orientation.Horizontal)
    s.setRange(int(lo * scale), int(hi * scale))
    s.setValue(int(value * scale))
    return s


# ---------------------------------------------------------------- Dashboard
class DashboardPage(QWidget):
    def __init__(self, st: AppState):
        super().__init__()
        self.st = st
        frame, lay = page_frame("Dashboard", "Everything at a glance. All processing runs on this computer.")
        self.call = StartCall(st, self, lambda: self.refresh())
        top = QHBoxLayout()
        top.addWidget(self.call.button())
        top.addWidget(label("One click: twin on, invite link created and copied, host page opened.", "muted"))
        top.addStretch()
        lay.addLayout(top)
        grid = QGridLayout()
        grid.setSpacing(12)
        names = ["Digital twin", "Reference identity", "Camera", "Microphone / audio", "Voice", "Processing mode",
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
            c["Digital twin"].set(f"Live - {stats.fps:.0f} FPS ({stats.quality})", "good")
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
        c["Processing mode"].set("Local (free)", "good")
        u = hardware.usage()
        c["CPU"].set(f"{u['cpu_percent']:.0f}%", "warn" if u["cpu_percent"] > 85 else "")
        c["Memory"].set(f"{u['ram_percent']:.0f}% (app {u['app_ram_mb']} MB)")
        c["GPU"].set(st.hw.gpu_text + (" - CUDA" if st.hw.has_cuda else " - not used"))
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
        frame, lay = page_frame("Twin Studio", "Create your twin from your own photo, then tune how it moves.")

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
        side_row = QHBoxLayout()
        add_side = QPushButton("Add side photos...")
        add_side.clicked.connect(self.add_side_photos)
        clear_side = QPushButton("Remove side photos")
        clear_side.clicked.connect(self.clear_side_photos)
        side_row.addWidget(add_side)
        side_row.addWidget(clear_side)
        side_row.addStretch()
        l4.addWidget(self.list)
        l4.addLayout(row)
        l4.addLayout(side_row)
        l4.addWidget(label("Optional: add 1 or 2 photos of the same person with the head turned a quarter "
                           "to the left and/or right. When you turn your head, the twin then shows the real "
                           "side of the face instead of stretching the front photo. Same light and clothes "
                           "as the front photo work best.", "muted"))
        lay.addWidget(g4)

        # full body (optional)
        g6 = QGroupBox("Full body (optional) - your body moves too")
        l6 = QVBoxLayout(g6)
        l6.addWidget(label("Record short videos of yourself with this computer's camera. In calls, your "
                           "recorded body plays (breathing, small moves), your LIVE face is put on top, and when "
                           "you raise your hand or wave, your raise-hand or wave video plays. Select a twin above "
                           "first. Then switch on <b>Full body</b> in Live Session.", "muted"))
        self.body_status = label("", "muted")
        l6.addWidget(self.body_status)
        brow = QHBoxLayout()
        self.body_btns = {}
        for kind, text in (("idle", "1. Record sitting video"), ("hand", "2. Record raise-hand video"),
                           ("wave", "3. Record wave video")):
            b = QPushButton(text)
            b.clicked.connect(lambda _=False, k=kind: self.record_body(k))
            brow.addWidget(b)
            self.body_btns[kind] = b
        brow.addStretch()
        l6.addLayout(brow)
        brow2 = QHBoxLayout()
        imp = QPushButton("Use a video file instead...")
        imp.clicked.connect(self.import_body_video)
        clr = QPushButton("Remove body videos")
        clr.clicked.connect(self.clear_body_videos)
        brow2.addWidget(imp)
        brow2.addWidget(clr)
        brow2.addStretch()
        l6.addLayout(brow2)
        lay.addWidget(g6)
        self.list.currentItemChanged.connect(lambda *a: self.refresh_body_status())
        self.camera_factory = lambda: open_camera(self.st.settings.camera_index)   # replaceable in tests
        self._body_dialog = None

        # tuning
        g5 = QGroupBox("Animation")
        l5 = QGridLayout(g5)
        s = st.settings
        self.expr = slider(0.0, 1.6, s.expression_gain)
        self.head = slider(0.0, 1.5, s.head_motion_gain)
        self.smooth = slider(0.0, 1.0, s.smoothing)
        self.limit = slider(0.08, 0.3, s.max_head_turn)
        for i, (name, w, tip) in enumerate([
            ("Expression strength", self.expr, "How strongly smiles, brows and mouth follow you"),
            ("Head movement", self.head, "How much the twin follows your head tilt and position"),
            ("Smoothing", self.smooth, "Higher = calmer, less jitter; lower = more responsive"),
            ("Movement limit", self.limit, "Stops big movements that would distort the photo")]):
            l5.addWidget(label(name), i, 0)
            l5.addWidget(w, i, 1)
            l5.addWidget(label(tip, "muted"), i, 2)
            w.valueChanged.connect(self.tuning_changed)
        lay.addWidget(g5)
        lay.addStretch()
        QVBoxLayout(self).addWidget(frame)
        self.layout().setContentsMargins(0, 0, 0, 0)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(50)
        self.refresh_list()
        self.refresh_body_status()
        self.update_create_enabled()
        self.name_edit.textChanged.connect(self.update_create_enabled)
        self.consent_box.toggled.connect(self.update_create_enabled)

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
            extra = f"   + {p.side_photos} side photo{'s' if p.side_photos != 1 else ''}" if p.side_photos else ""
            if p.body_clips:
                extra += "   + full body"
            it = QListWidgetItem(("● " if p.id == active else "   ") + p.name + "   "
                                 + time.strftime("%Y-%m-%d", time.localtime(p.created_at)) + extra)
            it.setData(Qt.ItemDataRole.UserRole, p.id)
            self.list.addItem(it)

    # ----- full body -----
    def _body_twin(self) -> Optional[str]:
        pid = self._selected() or self.st.settings.active_profile
        if not pid:
            QMessageBox.information(self, APP_NAME, "Create a twin first (steps 1-3), or select one in 'Your twins'.")
            return None
        if self.st.session_running:
            QMessageBox.information(self, APP_NAME, "Stop the live session first (it uses the camera).")
            return None
        return pid

    def refresh_body_status(self):
        pid = self._selected() or self.st.settings.active_profile
        have = ()
        for p in self.st.profiles.list():
            if p.id == pid:
                have = p.body_clips
        names = {"idle": "sitting", "hand": "raise hand", "wave": "wave"}
        if not pid:
            txt = "No twin selected."
        elif not have:
            txt = "No body videos yet. Start with <b>1. Record sitting video</b> (needed)."
        else:
            txt = "Recorded: " + ", ".join(names[k] for k in ("idle", "hand", "wave") if k in have) + "."
            if "idle" not in have:
                txt += " <span style='color:#FFC66D'>The sitting video is still needed.</span>"
            else:
                txt += " Switch on <b>Full body</b> in Live Session."
        self.body_status.setText(txt)

    def record_body(self, kind: str):
        pid = self._body_twin()
        if not pid:
            return
        if self.camcheck:
            self.camcheck.stop()
            self.camcheck = None
        from .bodyrecord import BodyRecordDialog

        def saved(clip):
            self.st.profiles.save_body_clip(pid, clip)
        self._body_dialog = BodyRecordDialog(kind, self.camera_factory, saved, self)
        self._body_dialog.finished.connect(lambda *_: (self.refresh_list(), self.refresh_body_status()))
        self._body_dialog.open()

    def import_body_video(self):
        pid = self._body_twin()
        if not pid:
            return
        from ..body import clips as C
        path, _ = QFileDialog.getOpenFileName(self, "Choose a video of yourself", str(Path.home()),
                                              "Videos (*.mp4 *.mov *.avi *.mkv *.webm)")
        if not path:
            return
        kinds = ["idle", "hand", "wave"]
        kind, ok = QInputDialog.getItem(self, APP_NAME, "What does this video show?",
                                        ["Sitting (needed)", "Raising a hand", "Waving"], 0, False)
        if not ok:
            return
        kind = kinds[["Sitting (needed)", "Raising a hand", "Waving"].index(kind)]
        try:
            frames, fps = C.read_video(path)
            clip = C.prepare(kind, frames, fps)
            self.st.profiles.save_body_clip(pid, clip)
            QMessageBox.information(self, APP_NAME, f"Saved ({clip.seconds:.0f} s).")
        except C.ClipProblem as e:
            QMessageBox.warning(self, APP_NAME, str(e))
        self.refresh_list()
        self.refresh_body_status()

    def clear_body_videos(self):
        pid = self._selected() or self.st.settings.active_profile
        if not pid:
            return
        if self.st.session_running:
            QMessageBox.information(self, APP_NAME, "Stop the live session first.")
            return
        n = self.st.profiles.clear_body_clips(pid)
        QMessageBox.information(self, APP_NAME, f"Removed {n} body video(s)." if n else "This twin has no body videos.")
        self.refresh_list()
        self.refresh_body_status()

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

    @staticmethod
    def _read_image(path: str):
        data = np.fromfile(path, np.uint8)  # works with non-ASCII Windows paths
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        h, w = bgr.shape[:2]
        if max(h, w) > 1600:
            s = 1600 / max(h, w)
            bgr = cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def add_side_photos(self):
        pid = self._selected() or self.st.settings.active_profile
        if not pid:
            QMessageBox.information(self, APP_NAME, "Create or select a twin first.")
            return
        if self.st.session_running:
            QMessageBox.information(self, APP_NAME, "Stop the live session first, then add side photos.")
            return
        paths, _ = QFileDialog.getOpenFileNames(self, f"Choose up to {MAX_SIDE_PHOTOS} side photos",
                                                str(Path.home()), "Images (*.jpg *.jpeg *.png *.bmp *.webp)")
        if not paths:
            return
        try:
            _, front_lm, _ = self.st.profiles.load(pid)
        except Exception as e:
            QMessageBox.warning(self, APP_NAME, f"Could not open the twin: {e}")
            return
        report = []
        for path in paths[:MAX_SIDE_PHOTOS]:
            name = Path(path).name
            rgb = self._read_image(path)
            if rgb is None:
                report.append(f"✗ {name}: could not open this image.")
                continue
            chk = check_side_photo(rgb, front_lm)
            if not chk.ok:
                report.append(f"✗ {name}: " + " ".join(chk.problems))
                continue
            try:
                self.st.profiles.add_side_photo(pid, rgb, chk.landmarks)
            except Exception as e:
                report.append(f"✗ {name}: {e}")
                continue
            report.append(f"✓ {name} added." + (" Note: " + " ".join(chk.warnings) if chk.warnings else ""))
        self.st.set_active(self.st.settings.active_profile)  # reload cached twin
        self.refresh_list()
        report.append("\nIn Live Session, turn your head slowly to each side once while relaxed - "
                      "the twin learns each side photo by itself.")
        QMessageBox.information(self, APP_NAME, "\n".join(report))

    def clear_side_photos(self):
        pid = self._selected() or self.st.settings.active_profile
        if not pid:
            return
        if self.st.session_running:
            QMessageBox.information(self, APP_NAME, "Stop the live session first.")
            return
        n = self.st.profiles.clear_side_photos(pid)
        self.refresh_list()
        QMessageBox.information(self, APP_NAME, f"Removed {n} side photo(s)." if n else "This twin has no side photos.")

    def tuning_changed(self):
        s = self.st.settings
        s.expression_gain = self.expr.value() / 100
        s.head_motion_gain = self.head.value() / 100
        s.smoothing = self.smooth.value() / 100
        s.max_head_turn = self.limit.value() / 100
        s.save()
        if self.st.pipeline:
            self.st.pipeline.update_params(self.st.engine_params(), s.smoothing)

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
        self.calib_btn = QPushButton("Re-calibrate (relax face, look straight)")
        self.calib_btn.clicked.connect(lambda: self.st.pipeline and self.st.pipeline.calibrate())
        self.call = StartCall(st, self, on_change)
        top.addWidget(self.start_btn)
        top.addWidget(self.calib_btn)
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
        self.quality_combo = QComboBox()
        self.quality_combo.addItems(["auto", "low", "medium", "high"])
        self.quality_combo.setCurrentText(s.quality)
        self.chk_face = QCheckBox("Facial animation")
        self.chk_face.setChecked(s.animate_face)
        self.chk_voice = QCheckBox("Clean up voice (noise gate)")
        self.chk_voice.setChecked(s.voice_processing)
        self.chk_vcam = QCheckBox("Send to virtual camera (OBS)")
        self.chk_vcam.setChecked(s.virtual_camera)
        self.chk_sync = QCheckBox("Keep lips in sync with audio")
        self.chk_sync.setChecked(s.av_sync)
        self.chk_light = QCheckBox("Match my room light")
        self.chk_light.setChecked(s.match_room_light)
        self.chk_body = QCheckBox("Full body (uses your body videos)")
        self.chk_body.setChecked(getattr(s, "full_body", False))
        self.chk_body.setToolTip("Record body videos first in Twin Studio -> Full body.")
        rows = [("Camera", self.cam_combo), ("Microphone", self.mic_combo),
                ("Send my voice to", self.out_combo), ("Output size", self.res_combo),
                ("Frame rate", self.fps_spin), ("Quality", self.quality_combo)]
        for i, (n, w) in enumerate(rows):
            gl.addWidget(label(n), i, 0)
            gl.addWidget(w, i, 1)
        gl.addWidget(refresh, 0, 2)
        for i, c in enumerate([self.chk_face, self.chk_voice, self.chk_vcam, self.chk_sync, self.chk_light,
                               self.chk_body]):
            gl.addWidget(c, i + 1, 2)
        lay.addWidget(g)
        lay.addWidget(label("Camera, devices, size, frame rate and quality apply when you start a session. "
                            "Animation sliders (Twin Studio) apply instantly.", "muted"))
        lay.addStretch()
        QVBoxLayout(self).addWidget(frame)
        self.layout().setContentsMargins(0, 0, 0, 0)

        for w in (self.cam_combo, self.mic_combo, self.out_combo, self.res_combo, self.quality_combo):
            w.currentIndexChanged.connect(self.save_options)
        self.fps_spin.valueChanged.connect(self.save_options)
        for c in (self.chk_face, self.chk_voice, self.chk_vcam, self.chk_sync, self.chk_light, self.chk_body):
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
        s.quality = self.quality_combo.currentText()
        s.animate_face = self.chk_face.isChecked()
        s.voice_processing = self.chk_voice.isChecked()
        s.virtual_camera = self.chk_vcam.isChecked()
        s.av_sync = self.chk_sync.isChecked()
        s.match_room_light = self.chk_light.isChecked()
        s.full_body = self.chk_body.isChecked()
        s.save()
        if self.st.pipeline:
            self.st.pipeline.cfg.match_light = s.match_room_light
        if self.st.pipeline:
            self.st.pipeline.update_params(self.st.engine_params())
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
            if getattr(self.st.settings, "full_body", False) and not self.st.pipeline._body_clips:
                QMessageBox.information(self, APP_NAME, "Full body is on, but this twin has no sitting video yet, "
                                        "so only the face moves. Record one in Twin Studio -> Full body.")
            self.start_btn.setText("Stop session")
        self.on_change()

    @staticmethod
    def _side_status(p) -> str:
        eng = getattr(p, "_engine", None)
        n = getattr(eng, "view_count", 0)
        if not n:
            return ""
        ready = eng.views_ready
        if ready < n:
            return (f"<br>Side photos: {ready} of {n} ready "
                    "<span style='color:#FFC66D'>(turn your head slowly to each side once, relaxed)</span>")
        return f"<br>Side photos: {n} of {n} ready"

    @staticmethod
    def _cloud_status(p) -> str:
        eng = getattr(p, "_engine", None)
        name = getattr(eng, "name", "")
        st = getattr(eng, "stats", None) if name in ("cloud_face", "liveportrait") else None
        if not st:
            return ""
        if name == "liveportrait":
            return f"<br>Pro: {st.get('delay_ms', 0)} ms per face on {st.get('gpu', 'GPU')}"
        left = st.get("left_h")
        hours = f" | {left:.1f} hours left" if isinstance(left, (int, float)) else ""
        return f"<br>Cloud: {st.get('delay_ms', 0)} ms delay{hours}"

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
            f"Status: {s.status}<br>FPS: {s.fps:.1f}  |  Quality: {s.quality}<br>"
            f"Tracking {s.track_ms:.0f} ms  |  Twin {s.render_ms:.0f} ms<br>"
            f"Audio delay: {audio}<br>End-to-end: {s.latency_ms:.0f} ms<br>Virtual camera: {s.vcam}"
            + f"<br>Engine: {ENGINES[s.engine].title if s.engine in ENGINES else s.engine}"
            + self._cloud_status(p)
            + self._side_status(p)
            + (f"<br>Body: {s.body}" if s.body else "")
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
        frame, lay = page_frame("Settings", "Privacy, engines, setup help and costs.")

        g1 = QGroupBox("Privacy and your data")
        l1 = QVBoxLayout(g1)
        l1.addWidget(label("Photos and twin data are encrypted on this computer and locked to your Windows "
                           "account. Nothing is used to train AI. Nothing is uploaded, except while Cloud Face is "
                           "in use: then your face picture and camera frames go to the Cloud Face server for that "
                           "call only and are not stored there. Standard and Pro never send your face anywhere.",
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

        g2 = QGroupBox("Twin engines")
        l2 = QVBoxLayout(g2)
        # only engines that are installed and proven to work on this computer are shown
        from .. import upgrades
        for name in upgrades.usable_engines(st.settings, st.gpu_key):
            cls = ENGINES[name]
            l2.addWidget(label(f"<b>{cls.title}</b> - {cls.description}<br>"
                               "<span style='color:#6EE7A8'>Ready on this computer</span>"))
        l2.addWidget(label("Better quality (Pro or Cloud): open <b>Upgrades</b> in the menu.", "muted"))
        hw = st.hw
        l2.addWidget(label(f"This computer: {hw.cpu}, {hw.threads} threads, {hw.ram_gb} GB RAM, "
                           f"GPU: {hw.gpu_text}", "muted"))
        lay.addWidget(g2)

        g3 = QGroupBox("Cloud processing")
        l3 = QVBoxLayout(g3)
        l3.addWidget(label("Off. This version runs 100% on your computer. Cloud processing is not built in "
                           "and will never start without your clear approval and a spending limit.", "muted"))
        lay.addWidget(g3)

        g4 = QGroupBox("Usage and costs")
        l4 = QVBoxLayout(g4)
        l4.addWidget(label("AI processing cost: $0 (local). No subscriptions, no API keys, no accounts.", "good"))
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
            "You can change its wording below (for example 'Digital presenter' or 'Acme Virtual Host').")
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
        bench = data_dir() / "benchmark.json"
        if bench.exists():
            bench.unlink()
        self.on_change()
        QMessageBox.information(self, APP_NAME, f"Deleted {n} twin(s).")
