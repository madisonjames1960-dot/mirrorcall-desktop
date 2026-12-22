"""Upgrades page: set up the two looks.

- Face Swap: a free (slow) test on this laptop, and smooth calls on a cloud GPU with an access code.
- Full Look: the photo takes over your whole look, on a live video platform you connect (Xmax, Decart or fal.ai).

Every button here does something real. "Test" runs the look and only switches it on if it is smooth.
"""
from __future__ import annotations

import datetime
import threading
from typing import Optional

from PySide6.QtCore import QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QCheckBox, QComboBox, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QPushButton,
                               QVBoxLayout, QWidget)

from .. import cloud, faceswap, upgrades
from ..engines import ENGINES
from ..engines import full_look
from .falaccount import FalAccountBox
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
        frame, lay = page_frame("Upgrades", "Set up your look: Face Swap (your body, new face) or Full Look "
                                "(the photo takes over your whole look).")

        g0 = QGroupBox("Now in use")
        l0 = QVBoxLayout(g0)
        self.now_lbl = label("")
        l0.addWidget(self.now_lbl)
        lay.addWidget(g0)

        # ---- free Face Swap test on this laptop (before paying for a cloud GPU) ----
        g4 = QGroupBox("Face Swap on this laptop (free, slow - for checking the look)")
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
        self.local_check.setChecked(bool(st.settings.local_swap_test))
        self.local_check.toggled.connect(self.local_toggled)
        l4.addWidget(self.local_check)
        lay.addWidget(g4)

        # ---- Face Swap on a cloud GPU (access code) ----
        g3 = QGroupBox("Face Swap on a cloud GPU (smooth - for real calls)")
        l3 = QVBoxLayout(g3)
        self.cloud_lbl = label("")
        l3.addWidget(self.cloud_lbl)
        r3 = QHBoxLayout()
        self.cloud_btn = QPushButton("Request a cloud access code")
        self.cloud_btn.setObjectName("primary")
        self.cloud_btn.clicked.connect(self.request)
        r3.addWidget(self.cloud_btn)
        r3.addStretch()
        l3.addLayout(r3)
        self.code_row = QWidget()               # where the customer pastes the access code they bought
        cr = QHBoxLayout(self.code_row)
        cr.setContentsMargins(0, 0, 0, 0)
        self.code_edit = QLineEdit()
        self.code_edit.setPlaceholderText("Have an access code? Paste it here (starts with MCF1.)")
        self.activate_btn = QPushButton("Activate")
        self.activate_btn.clicked.connect(self.activate_code)
        cr.addWidget(self.code_edit, 1)
        cr.addWidget(self.activate_btn)
        l3.addWidget(self.code_row)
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
        l3.addWidget(self.face_actions)
        lay.addWidget(g3)
        self.code_msg = ""

        # ---- Face Swap look (used by the laptop test and the cloud) ----
        g5 = QGroupBox("Face Swap look")
        l5 = QVBoxLayout(g5)
        self.hq_check = QCheckBox("High quality - sharper eyes, teeth and skin (recommended; slower on a laptop)")
        self.hq_check.setChecked(bool(st.settings.swap_high_quality))
        self.hq_check.toggled.connect(self.look_changed)
        self.mouth_check = QCheckBox("Show my real mouth inside the new face (teeth and tongue move naturally)")
        self.mouth_check.setChecked(bool(st.settings.swap_keep_mouth))
        self.mouth_check.toggled.connect(self.look_changed)
        l5.addWidget(self.hq_check)
        l5.addWidget(self.mouth_check)
        l5.addWidget(label("The face's lighting is matched to your room automatically. Body skin colour: "
                           "Twin Studio. Changes apply to the next session."))
        lay.addWidget(g5)

        # ---- Full Look: the photo takes over the whole look, on a platform the user connects ----
        g6 = QGroupBox("Full Look - the photo takes over your whole look (face, hair, head, body)")
        l6 = QVBoxLayout(g6)
        l6.addWidget(label("Runs on a live AI video platform: your webcam is redrawn live as the person in your "
                           "photo, doing your movements. Paid per second from your own account on that platform. "
                           "Needs good internet. The look is AI-generated, so it can look slightly different "
                           "from a camera picture. Personal use: your own photo, a made-up face, or someone "
                           "who agreed."))
        prow = QHBoxLayout()
        prow.addWidget(label("Platform:"))
        self.platform_box = QComboBox()
        self._platform_ids = list(full_look.PLATFORMS)
        for pid in self._platform_ids:
            self.platform_box.addItem(full_look.PLATFORMS[pid].title)
        cur = full_look.current_platform()
        self.platform_box.setCurrentIndex(self._platform_ids.index(cur) if cur in self._platform_ids else 0)
        self.platform_box.currentIndexChanged.connect(self.platform_changed)
        prow.addWidget(self.platform_box, 1)
        prow.addWidget(label("Model:"))
        self.model_box = QComboBox()
        self.model_box.currentIndexChanged.connect(self.model_changed)
        prow.addWidget(self.model_box, 1)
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
        self.look_box.setCurrentIndex(1 if st.settings.look_mode == "full" else 0)
        self.look_box.currentIndexChanged.connect(self.look_mode_changed)
        urow.addWidget(self.look_box, 1)
        l6.addLayout(urow)
        lay.addWidget(g6)
        self.fal_box = FalAccountBox(lambda url: self.open_url(url))     # balance and spend (fal.ai only)
        lay.addWidget(self.fal_box)
        self._full_testing = None
        self._full_result = None
        self.full_timer = QTimer(self)
        self.full_timer.timeout.connect(self._poll_full_test)
        self._dl = None            # (progress 0..1, error or None, done)
        self._speed = None         # (running, result text)
        self.local_timer = QTimer(self)
        self.local_timer.timeout.connect(self._poll_local)

        lay.addStretch()
        QVBoxLayout(self).addWidget(frame)
        self.layout().setContentsMargins(0, 0, 0, 0)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._poll_test)
        self._fill_models()
        self.refresh()

    def showEvent(self, e):
        super().showEvent(e)
        if full_look.current_platform() == "fal":
            self.fal_box.check_if_old()        # opening the page reads the balance (if it is a few minutes old)

    # ---------- state ----------
    def _fill_models(self) -> None:
        plat = full_look.PLATFORMS[full_look.current_platform()]
        cur = full_look.current_model()
        self.model_box.blockSignals(True)
        self.model_box.clear()
        for mid, name in plat.models:
            self.model_box.addItem(name, mid)
        i = self.model_box.findData(cur)
        if i < 0:                                   # set by an env override: show it as it is
            self.model_box.addItem(cur, cur)
            i = self.model_box.count() - 1
        self.model_box.setCurrentIndex(i)
        self.model_box.blockSignals(False)

    def _refresh_full(self) -> None:
        plat = full_look.PLATFORMS[full_look.current_platform()]
        self.fal_box.setVisible(plat.id == "fal")
        if plat.id == "fal":
            self.fal_box.update_view()
        name = plat.short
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
        ok = "full_look" in upgrades.usable_engines(self.st.settings)
        self.look_box.model().item(1).setEnabled(ok)
        if not ok and self.look_box.currentIndex() == 1:
            self.look_box.blockSignals(True)
            self.look_box.setCurrentIndex(0)
            self.look_box.blockSignals(False)

    def refresh(self) -> None:
        self._refresh_full()
        st = self.st
        engine = st.chosen_engine()
        running = st.pipeline.stats.engine if st.pipeline else None
        if engine is None:
            self.now_lbl.setText(_c("No look is set up yet: download the free laptop files below to try Face Swap, "
                                    "add a cloud access code for smooth calls, or connect a platform for "
                                    "Full Look.", WARN))
        else:
            title = ENGINES[engine].title if engine in ENGINES else engine
            self.now_lbl.setText(f"<b>{title}</b>" + (f" - {_c('in use in your live session', GOOD)}" if running else "")
                                 + "<br>" + _c("If the look drops during a call, MirrorCall shows the last picture, "
                                               "says 'Reconnecting' and reconnects by itself. Your real face is "
                                               "never shown.", MUTED))
        self._refresh_cloud()
        self._refresh_local()

    def _refresh_cloud(self) -> None:
        about = ("Smooth Face Swap for real calls: your real body, hands and room with the chosen face. "
                 "It runs on a powerful rented graphics server, so it works on any laptop. Needs "
                 "good internet (Wi-Fi or strong 4G/5G). Priced per hour of use.")
        code = cloud.load_code()
        test = upgrades.saved_tests(self.st.settings).get("cloud_swap")
        lbl = self.cloud_lbl
        extra = ("<br>" + self.code_msg) if self.code_msg else ""
        if self._testing == "cloud_swap":
            lbl.setText("Testing your cloud Face Swap connection… (about 10 seconds)")
            show_req, show_code, show_actions = False, False, False
        elif code is None:
            lbl.setText(about + extra)
            show_req, show_code, show_actions = True, True, False
        elif code.expired:
            day = datetime.date.fromtimestamp(code.expires).strftime("%d %b %Y")
            lbl.setText(_c(f"Your access code expired on {day}. Request a new one to keep using cloud Face Swap.",
                           WARN) + extra)
            show_req, show_code, show_actions = True, True, True
        elif test and test.get("ok"):
            lbl.setText(_c(f"✓ Cloud Face Swap is active for {code.customer}. {test['message']}", GOOD) + "<br>"
                        + _c("It is used automatically in your calls.", MUTED) + extra)
            show_req, show_code, show_actions = False, False, True
        elif test:
            lbl.setText(_c(f"Your access code is saved, but the connection test did not pass: {test['message']}", WARN)
                        + extra)
            show_req, show_code, show_actions = False, False, True
        else:
            lbl.setText("Your access code is saved. Run the connection test to switch cloud Face Swap on." + extra)
            show_req, show_code, show_actions = False, False, True
        self.cloud_btn.setVisible(show_req)
        self.code_row.setVisible(show_code)
        self.face_actions.setVisible(show_actions)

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
                from ..samples import sample_face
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
        try:
            full_look.save_key(self.decart_edit.text())
        except ValueError as e:
            self.full_lbl.setText(_c(str(e), WARN))
            return
        self.decart_edit.clear()
        if full_look.current_platform() == "fal":
            self.fal_box.key_changed()
        self.run_full_test()

    def _forget_full_test(self):
        tests = upgrades.saved_tests(self.st.settings)
        tests.pop("full_look", None)
        self.st.settings.extra = dict(self.st.settings.extra or {})
        self.st.settings.extra["engine_tests"] = tests

    def _reset_full_look(self) -> None:
        """A new platform, model or key must pass its own test before it is used in calls."""
        self._forget_full_test()
        self.st.settings.look_mode = "swap"
        self.st.settings.save()
        self.look_box.blockSignals(True)
        self.look_box.setCurrentIndex(0)
        self.look_box.blockSignals(False)
        self.full_pic.hide()

    def platform_changed(self, i: int):
        full_look.set_platform(self._platform_ids[i])
        self._reset_full_look()
        self._fill_models()
        self.refresh()

    def model_changed(self, i: int):
        mid = self.model_box.itemData(i)
        try:
            full_look.set_model(mid)
        except ValueError as e:
            self.full_lbl.setText(_c(str(e), WARN))
            return
        self._reset_full_look()
        self.refresh()

    def forget_decart_key(self):
        full_look.forget_key()
        if full_look.current_platform() == "fal":
            self.fal_box.key_changed()
        self._reset_full_look()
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

    # ---------- cloud Face Swap code ----------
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
        self._forget_test("cloud_swap")
        self.start_cloud_test()

    def remove_code(self) -> None:
        cloud.forget_code()
        self._forget_test("cloud_swap")
        self.code_msg = _c("Access code removed from this computer.", MUTED)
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
        self._testing, self._test_result = "cloud_swap", None
        self.code_msg = ""
        self.refresh()

        def work():
            try:
                self._test_result = upgrades.test_cloud()
            except Exception as e:           # never leave the page stuck on "Testing..."
                self._test_result = upgrades.EngineTest("cloud_swap", False, 0.0, f"Test failed: {e}")

        threading.Thread(target=work, daemon=True).start()
        self.timer.start(300)

    def request(self, *_) -> None:
        self.open_url(upgrades.request_link(self.st.settings.upgrade_contact, self.st.hw))

    def _poll_test(self) -> None:
        if self._test_result is None:
            return
        self.timer.stop()
        upgrades.save_test(self.st.settings, self._test_result, "")
        if getattr(self._test_result, "switched_to_fast", False):
            self.st.settings.swap_high_quality = False
            self.hq_check.blockSignals(True)
            self.hq_check.setChecked(False)
            self.hq_check.blockSignals(False)
        self.st.settings.save()
        self._testing = None
        self.refresh()
        self.on_change()
