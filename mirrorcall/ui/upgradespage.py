"""Upgrades page: Cloud Face and Cloud Full Body (and, if switched on, local Pro).

Every button here does something real:
- "Check again" re-reads the graphics card.
- "Test" runs the engine on this computer and only switches it on if it is smooth.
- "Request ... upgrade" opens WhatsApp to the seller with this computer's details filled in.
"""
from __future__ import annotations

import threading
from typing import Optional

from PySide6.QtCore import QTimer, QUrl
from PySide6.QtGui import QDesktopServices
import datetime

from PySide6.QtWidgets import (QCheckBox, QComboBox, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QPushButton,
                               QVBoxLayout, QWidget)

from .. import cloud, faceswap, upgrades
from ..engines import ENGINES
from .state import AppState
from .widgets import label

GOOD, WARN, BAD, MUTED = "#6EE7A8", "#FFC66D", "#FF7B7B", "#9aa3b2"


def _c(text: str, color: str) -> str:
    return f"<span style='color:{color}'>{text}</span>"


class UpgradesPage(QWidget):
    def __init__(self, st: AppState, on_change):
        super().__init__()
        from .pages import page_frame
        self.st = st
        self.on_change = on_change
        self.open_url = lambda url: QDesktopServices.openUrl(QUrl(url))   # replaceable in tests
        self._test_result: Optional[upgrades.EngineTest] = None
        self._testing: Optional[str] = None
        frame, lay = page_frame("Upgrades", "Set up Face Swap: free on this laptop to check the look, or smooth on a "
                                "cloud GPU for real calls." if getattr(st.settings, "face_swap_only", False) else
                                "Better twin quality from powerful cloud servers - works on any laptop.")

        g0 = QGroupBox("Your twin engine now")
        l0 = QVBoxLayout(g0)
        self.now_lbl = label("")
        l0.addWidget(self.now_lbl)
        lay.addWidget(g0)

        g1 = QGroupBox("This computer")
        l1 = QVBoxLayout(g1)
        self.hw_lbl = label("")
        l1.addWidget(self.hw_lbl)
        r1 = QHBoxLayout()
        self.check_btn = QPushButton("Check again")
        self.check_btn.clicked.connect(lambda: self.refresh(recheck=True))
        r1.addWidget(self.check_btn)
        r1.addStretch()
        l1.addLayout(r1)
        lay.addWidget(g1)

        g2 = QGroupBox("Pro - photo-real, on this computer's NVIDIA graphics card")
        l2 = QVBoxLayout(g2)
        self.pro_lbl = label("")
        l2.addWidget(self.pro_lbl)
        r2 = QHBoxLayout()
        self.pro_btn = QPushButton("")
        self.pro_btn.setObjectName("primary")
        self.pro_btn.clicked.connect(self.pro_action)
        r2.addWidget(self.pro_btn)
        r2.addStretch()
        l2.addLayout(r2)
        lay.addWidget(g2)

        # ---- free Face Swap test on this laptop (before paying for a cloud GPU) ----
        g4 = QGroupBox("Test Face Swap free on this laptop (slow)")
        l4 = QVBoxLayout(g4)
        self.local_lbl = label("")
        l4.addWidget(self.local_lbl)
        r4 = QHBoxLayout()
        self.local_dl_btn = QPushButton(f"Download test files ({faceswap.ALL_MB} MB)")
        self.local_dl_btn.clicked.connect(self.download_local)
        self.local_speed_btn = QPushButton("Check speed on this laptop")
        self.local_speed_btn.clicked.connect(self.check_local_speed)
        r4.addWidget(self.local_dl_btn)
        r4.addWidget(self.local_speed_btn)
        r4.addStretch()
        l4.addLayout(r4)
        self.local_check = QCheckBox("Use the Face Swap test in my next live session")
        self.local_check.setChecked(bool(getattr(st.settings, "local_swap_test", False)))
        self.local_check.toggled.connect(self.local_toggled)
        l4.addWidget(self.local_check)
        lay.addWidget(g4)

        # ---- Face Swap look (used by the laptop test and the cloud) ----
        g5 = QGroupBox("Face Swap look")
        l5 = QVBoxLayout(g5)
        self.hq_check = QCheckBox("High quality - sharper eyes, teeth and skin (recommended; slower on a laptop)")
        self.hq_check.setChecked(bool(getattr(st.settings, "swap_high_quality", True)))
        self.hq_check.toggled.connect(self.look_changed)
        self.mouth_check = QCheckBox("Show my real mouth inside the new face (teeth and tongue move naturally)")
        self.mouth_check.setChecked(bool(getattr(st.settings, "swap_keep_mouth", False)))
        self.mouth_check.toggled.connect(self.look_changed)
        l5.addWidget(self.hq_check)
        l5.addWidget(self.mouth_check)
        l5.addWidget(label("The face's lighting is matched to your room automatically. Body skin colour: "
                           "Twin Studio. Changes apply to the next session."))
        lay.addWidget(g5)

        # ---- Full Look (Decart): the photo takes over the whole look ----
        g6 = QGroupBox("Full Look - the photo takes over your whole look (face, hair, head, body)")
        l6 = QVBoxLayout(g6)
        l6.addWidget(label("Runs on a rented live AI service: your webcam is redrawn live as the person in your "
                           "photo, doing your movements. Paid per second from your own account on that service. "
                           "Needs good internet. The look is AI-generated, so it can look slightly different "
                           "from a camera picture. Personal use: your own photo, a made-up face, or someone "
                           "who agreed."))
        from ..engines import full_look as _fl
        prow = QHBoxLayout()
        prow.addWidget(label("Platform:"))
        self.platform_box = QComboBox()
        self._platform_ids = list(_fl.PLATFORMS)
        for pid in self._platform_ids:
            self.platform_box.addItem(_fl.PLATFORMS[pid].title)
        cur = _fl.current_platform()
        self.platform_box.setCurrentIndex(self._platform_ids.index(cur) if cur in self._platform_ids else 0)
        self.platform_box.currentIndexChanged.connect(self.platform_changed)
        prow.addWidget(self.platform_box, 1)
        l6.addLayout(prow)
        self.platform_lbl = label("", "muted")
        self.platform_lbl.setOpenExternalLinks(True)
        l6.addWidget(self.platform_lbl)
        krow = QHBoxLayout()
        self.decart_edit = QLineEdit()
        self.decart_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.decart_edit.setPlaceholderText("Paste your API key")
        self.decart_save = QPushButton("Save and test")
        self.decart_save.clicked.connect(self.save_decart_key)
        self.decart_forget = QPushButton("Remove key")
        self.decart_forget.clicked.connect(self.forget_decart_key)
        krow.addWidget(self.decart_edit, 1)
        krow.addWidget(self.decart_save)
        krow.addWidget(self.decart_forget)
        l6.addLayout(krow)
        trow = QHBoxLayout()
        self.full_test_btn = QPushButton("Test Full Look (about 10 seconds)")
        self.full_test_btn.clicked.connect(self.run_full_test)
        trow.addWidget(self.full_test_btn)
        trow.addStretch()
        l6.addLayout(trow)
        self.full_lbl = label("")
        l6.addWidget(self.full_lbl)
        self.full_pic = QLabel()
        self.full_pic.setFixedSize(320, 180)
        self.full_pic.hide()
        l6.addWidget(self.full_pic)
        urow = QHBoxLayout()
        urow.addWidget(label("Use in calls:"))
        self.look_box = QComboBox()
        self.look_box.addItem("Face Swap - your face replaced (cheaper)")
        self.look_box.addItem("Full Look - the whole look from the photo (paid per second)")
        self.look_box.setCurrentIndex(1 if getattr(st.settings, "look_mode", "swap") == "full" else 0)
        self.look_box.currentIndexChanged.connect(self.look_mode_changed)
        urow.addWidget(self.look_box, 1)
        l6.addLayout(urow)
        lay.addWidget(g6)
        self._full_testing = None
        self._full_result = None
        self.full_timer = QTimer(self)
        self.full_timer.timeout.connect(self._poll_full_test)
        self._dl = None            # (progress 0..1, error or None, done)
        self._speed = None         # (running, result text)
        self.local_timer = QTimer(self)
        self.local_timer.timeout.connect(self._poll_local)

        self.cloud = {}
        self.cloud_groups = {}
        for kind, title, btn_text in (
                ("cloud_face", "Cloud Face - photo-real face and head", "Request Cloud Face"),
                ("cloud_body", "Cloud Full Body - the whole person moves", "Request Cloud Full Body")):
            g = QGroupBox(title)
            lg = QVBoxLayout(g)
            lbl = label("")
            lg.addWidget(lbl)
            r = QHBoxLayout()
            b = QPushButton(btn_text)
            b.setObjectName("primary")
            b.clicked.connect(lambda _=False, k=kind: self.request(k))
            r.addWidget(b)
            r.addStretch()
            lg.addLayout(r)
            lay.addWidget(g)
            self.cloud[kind] = (lbl, b)
            self.cloud_groups[kind] = g
            if kind == "cloud_face":
                face_layout = lg
        self.cloud_lbl, self.cloud_btn = self.cloud["cloud_face"]
        # where the customer pastes the access code they bought
        self.code_row = QWidget()
        cr = QHBoxLayout(self.code_row)
        cr.setContentsMargins(0, 0, 0, 0)
        self.code_edit = QLineEdit()
        self.code_edit.setPlaceholderText("Have an access code? Paste it here (starts with MCF1.)")
        self.activate_btn = QPushButton("Activate")
        self.activate_btn.clicked.connect(self.activate_code)
        cr.addWidget(self.code_edit, 1)
        cr.addWidget(self.activate_btn)
        face_layout.addWidget(self.code_row)
        self.face_actions = QWidget()
        fr = QHBoxLayout(self.face_actions)
        fr.setContentsMargins(0, 0, 0, 0)
        self.face_test_btn = QPushButton("Test connection")
        self.face_test_btn.clicked.connect(self.start_cloud_test)
        self.face_remove_btn = QPushButton("Remove code")
        self.face_remove_btn.clicked.connect(self.remove_code)
        fr.addWidget(self.face_test_btn)
        fr.addWidget(self.face_remove_btn)
        fr.addStretch()
        face_layout.addWidget(self.face_actions)
        # what the cloud does: animate the photo (Twin) or put the face on your real body (Face Swap)
        self.mode_row = QWidget()
        mr = QHBoxLayout(self.mode_row)
        mr.setContentsMargins(0, 0, 0, 0)
        mr.addWidget(label("Cloud mode:"))
        self.mode_box = QComboBox()
        self.mode_box.addItem("Twin - the photo comes alive", "face")
        self.mode_box.addItem("Face Swap - your body, new face (personal use only)", "swap")
        self.mode_box.setCurrentIndex(1 if getattr(st.settings, "cloud_mode", "face") == "swap" else 0)
        self.mode_box.currentIndexChanged.connect(self.mode_changed)
        mr.addWidget(self.mode_box, 1)
        face_layout.addWidget(self.mode_row)
        self.code_msg = ""
        self.groups = {"hw": g1, "pro": g2}
        # ---- Face Swap only: hide what is not Face Swap ----
        self.swap_only = bool(getattr(st.settings, "face_swap_only", False))
        if self.swap_only:
            for gw in (g1, g2, self.cloud_groups["cloud_body"]):
                gw.hide()
            g0.setTitle("Face Swap now")
            g4.setTitle("Face Swap on this laptop (free, slow - for checking the look)")
            self.cloud_groups["cloud_face"].setTitle("Face Swap on a cloud GPU (smooth - for real calls)")
            self.cloud_btn.setText("Request Cloud Face Swap")
            if getattr(st.settings, "cloud_mode", "face") != "swap":
                st.settings.cloud_mode = "swap"
                st.settings.save()
            self.mode_row.hide()
        lay.addStretch()
        QVBoxLayout(self).addWidget(frame)
        self.layout().setContentsMargins(0, 0, 0, 0)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._poll_test)
        self.pro = self.st.pro_check()
        self.refresh()

    # ---------- state ----------
    @property
    def pro_installed(self) -> bool:
        cls = ENGINES.get("liveportrait")
        return cls is not None and cls.availability() is None

    def _pro_test(self) -> Optional[dict]:
        t = upgrades.saved_tests(self.st.settings).get("liveportrait")
        return t if t and t.get("gpu", "") == self.st.gpu_key else None

    def _refresh_full(self) -> None:
        from ..engines import full_look
        plat = full_look.PLATFORMS[full_look.current_platform()]
        name = plat.title.split(" - ")[0]
        self.platform_lbl.setText(f"Get a key: <a href='{plat.key_page}'>{plat.key_page}</a> - price: {plat.price}. "
                                  "The key is kept only on this computer.")
        has_key = full_look.load_key() is not None
        self.decart_forget.setVisible(has_key)
        self.full_test_btn.setVisible(has_key)
        self.decart_edit.setPlaceholderText(f"{name} API key saved - paste a new one to replace it" if has_key
                                            else f"Paste your {name} API key")
        if self._full_testing is None:
            t = upgrades.saved_tests(self.st.settings).get("full_look")
            if not has_key:
                self.full_lbl.setText(f"No {name} key yet.")
            elif t:
                self.full_lbl.setText(_c(("Last test: " + t.get("message", "")), GOOD if t.get("ok") else WARN))
            else:
                self.full_lbl.setText("Key saved. Click Test Full Look.")
        ok = "full_look" in upgrades.usable_engines(self.st.settings, self.st.gpu_key)
        self.look_box.model().item(1).setEnabled(ok)
        if not ok and self.look_box.currentIndex() == 1:
            self.look_box.blockSignals(True)
            self.look_box.setCurrentIndex(0)
            self.look_box.blockSignals(False)

    def refresh(self, recheck: bool = False) -> None:
        if hasattr(self, "look_box"):
            self._refresh_full()
        if recheck:
            self.pro = self.st.pro_check(refresh=True)
        st, pro = self.st, self.pro
        engine = st.chosen_engine()
        title = ENGINES[engine].title if engine in ENGINES else engine
        running = st.pipeline.stats.engine if st.pipeline else None
        if getattr(self, "swap_only", False):
            if engine is None:
                self.now_lbl.setText(_c("Face Swap is not set up yet: download the free laptop files below to try "
                                        "it, or add a cloud access code for smooth calls.", WARN))
            else:
                self.now_lbl.setText(f"<b>{title}</b>" + (f" - {_c('in use in your live session', GOOD)}" if running else "")
                                     + "<br>" + _c("If Face Swap drops during a call, MirrorCall shows "
                                                   "'Reconnecting' and reconnects by itself. Your real face is "
                                                   "never shown.", MUTED))
        else:
            self.now_lbl.setText(f"<b>{title}</b>" + (f" - {_c('in use in your live session', GOOD)}" if running else "")
                             + "<br>" + _c("MirrorCall always picks the best engine that has passed a test on "
                                           "this computer. If an engine ever fails during a call, it switches "
                                           "to Standard by itself and your call continues.", MUTED))
        hw = st.hw
        lines = [f"{hw.cpu}, {hw.ram_gb:g} GB RAM", f"Graphics: {pro.gpu.name + f' ({pro.gpu.vram_gb:g} GB)' if pro.gpu else hw.gpu_text}",
                 _c(pro.summary, GOOD if pro.hardware_ok else WARN)] + [_c(r, MUTED) for r in pro.reasons]
        self.hw_lbl.setText("<br>".join(lines))

        # ---- Pro ----
        test = self._pro_test()
        if self._testing == "liveportrait":
            txt, btn, enabled = "Testing Pro on this computer… (about a minute)", "Testing…", False
        elif self.pro_installed and test and test.get("ok"):
            txt = _c(f"✓ Pro is installed and runs smoothly here ({test['fps']:.0f} frames/s). It is used automatically.", GOOD)
            btn, enabled = "Test again", True
        elif self.pro_installed and test:
            txt = _c(f"Pro is installed but did not pass the test here: {test['message']}", WARN) + "<br>" + \
                  _c("Standard is used instead. For the best quality on this computer, use Cloud.", MUTED)
            btn, enabled = "Test again", True
        elif self.pro_installed:
            txt = "Pro is installed. It will be switched on after a quick test proves it runs smoothly here."
            btn, enabled = "Test Pro on this computer", pro.hardware_ok
            if not pro.hardware_ok:
                txt += "<br>" + _c("This computer can't run it smoothly - use Cloud instead.", WARN)
        elif pro.hardware_ok:
            txt = _c("✓ Good news: this computer can run Pro.", GOOD) + "<br>" + \
                  _c("Request the Pro upgrade. After it is installed, MirrorCall tests it here and switches it on.", MUTED)
            btn, enabled = "Request Pro upgrade", True
        else:
            txt = _c("This computer can't run Pro smoothly.", WARN) + "<br>" + \
                  _c("Use the Cloud option below to get the better quality anyway.", MUTED)
            btn, enabled = "Not available on this computer", False
        self.pro_lbl.setText(txt)
        self.pro_btn.setText(btn)
        self.pro_btn.setEnabled(enabled)
        self.pro_btn.setVisible(enabled or self._testing == "liveportrait")   # no dead buttons

        # ---- Cloud (the options customers buy) ----
        safe = _c("It never starts or charges without your approval and a spending limit.", MUTED)
        self._refresh_cloud_face(safe)
        self._refresh_local()
        self.cloud["cloud_body"][0].setText(
            "Head, body and hands move like you. Uses the most powerful servers, so it costs more per hour - "
            "made for companies. Early access: set up after a test with your own photo."
            "<br>" + safe)
        show_pro = bool(getattr(self.st.settings, "show_pro_upgrade", False))
        if getattr(self, "swap_only", False):
            show_pro = False
        self.groups["pro"].setVisible(show_pro)
        self.groups["hw"].setVisible(show_pro)

    def _refresh_cloud_face(self, safe: str) -> None:
        about = ("Your face and head move like you, photo-real. It runs on a powerful rented graphics server, "
                 "so it works on any laptop. Needs good internet (Wi-Fi or strong 4G/5G). Priced per hour of use.")
        if getattr(self, "swap_only", False):
            about = ("Smooth Face Swap for real calls: your real body, hands and room with the chosen face. "
                     "It runs on a powerful rented graphics server, so it works on any laptop. Needs "
                     "good internet (Wi-Fi or strong 4G/5G). Priced per hour of use.")
        code = cloud.load_code()
        mode = getattr(self.st.settings, "cloud_mode", "face")
        test = upgrades.saved_tests(self.st.settings).get(self._engine_for(mode))
        what = "Face Swap" if mode == "swap" else "Cloud Face"
        lbl, req = self.cloud["cloud_face"]
        extra = ("<br>" + self.code_msg) if self.code_msg else ""
        if self._testing in ("cloud_face", "cloud_swap"):
            lbl.setText(f"Testing your {what} connection… (about 10 seconds)")
            show_req, show_code, show_actions = False, False, False
        elif code is None:
            lbl.setText(about + "<br>" + safe + extra)
            show_req, show_code, show_actions = True, True, False
        elif code.expired:
            day = datetime.date.fromtimestamp(code.expires).strftime("%d %b %Y")
            lbl.setText(_c(f"Your access code expired on {day}. Request a new one to keep using Cloud Face.", WARN)
                        + extra)
            show_req, show_code, show_actions = True, True, True
        elif test and test.get("ok"):
            lbl.setText(_c(f"✓ {what} is active for {code.customer}. {test['message']}", GOOD) + "<br>"
                        + _c("It is used automatically in your calls. If the internet drops, MirrorCall "
                             "switches to Standard by itself.", MUTED) + extra)
            show_req, show_code, show_actions = False, False, True
        elif test:
            lbl.setText(_c(f"Your access code is saved, but the connection test did not pass: {test['message']}", WARN)
                        + "<br>" + _c("Standard is used until a test passes.", MUTED) + extra)
            show_req, show_code, show_actions = False, False, True
        else:
            lbl.setText(f"Your access code is saved. Run the connection test to switch {what} on." + extra)
            show_req, show_code, show_actions = False, False, True
        req.setVisible(show_req)
        self.code_row.setVisible(show_code)
        self.face_actions.setVisible(show_actions)
        self.mode_row.setVisible(code is not None and not code.expired and self._testing is None
                                 and not getattr(self, "swap_only", False))

    # ---------- free Face Swap test on this laptop ----------
    def _refresh_local(self) -> None:
        ready = faceswap.models_ready()
        why = ENGINES["local_swap"].availability() if "local_swap" in ENGINES else "not available"
        txt = ("See how Face Swap looks with <b>your own camera</b> before paying for a cloud GPU: your real "
               "body, hands and room, with the face from your twin photo. It runs on this laptop's normal "
               "processor, so it is <b>slow</b> - often about 1 update per second or less; use <i>Check speed</i> "
               "to see yours. Good for checking the look, not for calls.<br>" + _c("Personal use only - the swap model's licence is non-commercial. "
                                         "Use your own face, a made-up face, or someone who agreed.", MUTED))
        dl = self._dl
        if dl and not dl[2]:
            txt += "<br>" + _c(f"Downloading… {dl[0] * 100:.0f}%", WARN)
        elif dl and dl[1]:
            txt += "<br>" + _c(dl[1], BAD)
        elif ready and why:
            txt += "<br>" + _c(why, WARN)
        elif ready:
            txt += "<br>" + _c("✓ Test files are ready.", GOOD)
        if self._speed:
            txt += "<br>" + (_c("Checking speed…", WARN) if self._speed[0] else self._speed[1])
        self.local_lbl.setText(txt)
        busy = bool(dl and not dl[2]) or bool(self._speed and self._speed[0])
        full = faceswap.models_ready(files=faceswap.ALL_FILES)
        self.local_dl_btn.setVisible(not full)
        if ready and not full:
            self.local_dl_btn.setText(f"Download the sharpener ({faceswap.ENHANCER_MB} MB) for High quality")
        self.local_dl_btn.setEnabled(not busy)
        usable = ready and not why
        self.local_speed_btn.setVisible(usable)
        self.local_speed_btn.setEnabled(not busy)
        self.local_check.setVisible(usable)

    def download_local(self) -> None:
        self._dl = [0.0, None, False]

        def work():
            try:
                faceswap.download_models(progress=lambda f: self._dl.__setitem__(0, f),
                                         files=faceswap.ALL_FILES)
            except Exception as e:
                self._dl[1] = f"Download failed: {e}. Check your internet and try again."
            self._dl[2] = True

        threading.Thread(target=work, daemon=True).start()
        self.local_timer.start(400)
        self.refresh()

    def check_local_speed(self) -> None:
        if self.st.session_running:
            self._speed = (False, _c("Stop the live session first, then check the speed.", WARN))
            self.refresh()
            return
        self._speed = (True, "")

        def work():
            try:
                import statistics
                import time as _t
                from .. import tracking
                from ..benchmark import sample_face
                img = sample_face()
                lm = tracking.detect_once(img)
                sw = faceswap.LocalSwapper()
                sw.set_quality(**faceswap.user_options())
                sw.set_source(img, lm)
                ms = []
                for _ in range(3):
                    t = _t.perf_counter()
                    sw.swap_face(img, lm)
                    ms.append((_t.perf_counter() - t) * 1000)
                m = statistics.median(ms)
                self._speed = (False, _c(f"On this laptop: about {1000 / m:.1f} updates per second "
                                         f"({m:.0f} ms per picture). A cloud GPU is much faster.", GOOD))
            except Exception as e:
                self._speed = (False, _c(f"Speed check failed: {e}", BAD))

        threading.Thread(target=work, daemon=True).start()
        self.local_timer.start(400)
        self.refresh()

    def _poll_local(self) -> None:
        self._refresh_local()
        if not (self._dl and not self._dl[2]) and not (self._speed and self._speed[0]):
            self.local_timer.stop()
            self.refresh()
            self.on_change()

    # ----- Full Look -----
    def save_decart_key(self):
        from ..engines import full_look
        try:
            full_look.save_key(self.decart_edit.text())
        except ValueError as e:
            self.full_lbl.setText(_c(str(e), WARN))
            return
        self.decart_edit.clear()
        self.run_full_test()

    def _forget_full_test(self):
        tests = upgrades.saved_tests(self.st.settings)
        tests.pop("full_look", None)
        self.st.settings.extra = dict(self.st.settings.extra or {})
        self.st.settings.extra["engine_tests"] = tests

    def platform_changed(self, i: int):
        from ..engines import full_look
        full_look.set_platform(self._platform_ids[i])
        self._forget_full_test()                      # a new platform must pass its own test
        self.st.settings.look_mode = "swap"
        self.st.settings.save()
        self.look_box.blockSignals(True)
        self.look_box.setCurrentIndex(0)
        self.look_box.blockSignals(False)
        self.full_pic.hide()
        self.refresh()

    def forget_decart_key(self):
        from ..engines import full_look
        full_look.forget_key()
        self._forget_full_test()
        self.st.settings.look_mode = "swap"
        self.st.settings.save()
        self.look_box.blockSignals(True)
        self.look_box.setCurrentIndex(0)
        self.look_box.blockSignals(False)
        self.full_pic.hide()
        self.refresh()

    def run_full_test(self):
        if self._full_testing is not None:
            return
        prof = self.st.active_profile()
        ref = (prof[1], prof[2]) if prof is not None else None      # your chosen photo (else a sample)
        self._full_result = None
        self.full_lbl.setText("Testing Full Look... (about 10-20 seconds)")
        self.full_test_btn.setEnabled(False)

        def work():
            try:
                self._full_result = upgrades.test_full_look(reference=ref)
            except Exception as e:
                self._full_result = (upgrades.EngineTest("full_look", False, 0.0, f"Test failed: {e}"), None)
        self._full_testing = threading.Thread(target=work, daemon=True)
        self._full_testing.start()
        self.full_timer.start(200)

    def _poll_full_test(self):
        if self._full_result is None:
            return
        self.full_timer.stop()
        self._full_testing = None
        self.full_test_btn.setEnabled(True)
        res, pic = self._full_result
        upgrades.save_test(self.st.settings, res, "")
        if res.ok and self.look_box.currentIndex() == 0:
            self.look_box.setCurrentIndex(1)          # passed: use it (saves look_mode)
        self.st.settings.save()
        self.full_lbl.setText(_c(res.message, GOOD if res.ok else WARN))
        if pic is not None:
            from .widgets import to_pixmap
            self.full_pic.setPixmap(to_pixmap(pic, 320, 180))
            self.full_pic.show()
        self.refresh()

    def look_mode_changed(self, i: int):
        self.st.settings.look_mode = "full" if i == 1 else "swap"
        self.st.settings.save()
        self.refresh()

    def look_changed(self, *_):
        self.st.settings.swap_high_quality = self.hq_check.isChecked()
        self.st.settings.swap_keep_mouth = self.mouth_check.isChecked()
        self.st.settings.save()

    def local_toggled(self, on: bool) -> None:
        self.st.settings.local_swap_test = bool(on)
        self.st.settings.save()
        self.refresh()
        self.on_change()

    # ---------- Cloud Face code ----------
    def activate_code(self) -> None:
        text = self.code_edit.text().strip()
        try:
            cloud.save_code(text)
        except ValueError as e:
            self.code_msg = _c(str(e), BAD)
            self.refresh()
            return
        self.code_edit.clear()
        self.code_msg = ""
        self._forget_test("cloud_face")
        self._forget_test("cloud_swap")
        self.start_cloud_test()

    def remove_code(self) -> None:
        cloud.forget_code()
        self._forget_test("cloud_face")
        self._forget_test("cloud_swap")
        self.code_msg = _c("Access code removed from this computer.", MUTED)
        self.refresh()
        self.on_change()

    @staticmethod
    def _engine_for(mode: str) -> str:
        return "cloud_swap" if mode == "swap" else "cloud_face"

    def mode_changed(self) -> None:
        mode = self.mode_box.currentData()
        self.st.settings.cloud_mode = mode
        self.st.settings.save()
        test = upgrades.saved_tests(self.st.settings).get(self._engine_for(mode))
        if cloud.load_code() is not None and not (test and test.get("ok")):
            self.start_cloud_test()          # first time in this mode: prove it works before using it
        else:
            self.refresh()
            self.on_change()

    def _forget_test(self, name: str) -> None:
        tests = upgrades.saved_tests(self.st.settings)
        if tests.pop(name, None) is not None:
            self.st.settings.extra = dict(self.st.settings.extra or {})
            self.st.settings.extra["engine_tests"] = tests
            self.st.settings.save()

    def start_cloud_test(self) -> None:
        if self.st.session_running:
            self.code_msg = _c("Stop the live session first, then run the test.", WARN)
            self.refresh()
            return
        mode = getattr(self.st.settings, "cloud_mode", "face")
        self._testing, self._test_result = self._engine_for(mode), None
        self.code_msg = ""
        self.refresh()

        name = self._testing

        def work():
            try:
                self._test_result = upgrades.test_cloud(mode)
            except Exception as e:           # never leave the page stuck on "Testing..."
                self._test_result = upgrades.EngineTest(name, False, 0.0, f"Test failed: {e}")

        threading.Thread(target=work, daemon=True).start()
        self.timer.start(300)

    # ---------- actions ----------
    def request(self, kind: str) -> None:
        self.open_url(upgrades.request_link(self.st.settings.upgrade_contact, kind, self.st.hw, self.pro))

    def pro_action(self) -> None:
        if self.pro_installed:
            self.start_test("liveportrait")
        else:
            self.request("pro")

    def start_test(self, name: str) -> None:
        if self.st.session_running:
            self.pro_lbl.setText(_c("Stop the live session first, then run the test.", WARN))
            return
        self._testing, self._test_result = name, None
        self.refresh()

        def work():
            self._test_result = upgrades.test_engine(name)

        threading.Thread(target=work, daemon=True).start()
        self.timer.start(300)

    def _poll_test(self) -> None:
        if self._test_result is None:
            return
        self.timer.stop()
        gpu = "" if self._test_result.engine in ("cloud_face", "cloud_swap") else self.st.gpu_key
        upgrades.save_test(self.st.settings, self._test_result, gpu)
        if getattr(self._test_result, "switched_to_fast", False):
            self.st.settings.swap_high_quality = False
            self.hq_check.blockSignals(True)
            self.hq_check.setChecked(False)
            self.hq_check.blockSignals(False)
        self.st.settings.save()
        self._testing = None
        self.refresh()
        self.on_change()
