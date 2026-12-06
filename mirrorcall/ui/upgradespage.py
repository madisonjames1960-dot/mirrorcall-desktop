"""Upgrades page: Cloud Face and Cloud Full Body (and, if switched on, local Pro).

Every button here does something real:
- "Check again" re-reads the graphics card.
- "Test" runs the engine on this computer and only switches it on if it is smooth.
- "Request ... upgrade" opens WhatsApp to the seller with this computer's details filled in.
- "Install Pro Pack" downloads the local GPU engine (opens a window with its progress),
  then MirrorCall tests it here and switches it on only if it is smooth.
"""
from __future__ import annotations

import subprocess
import threading
from typing import Optional

from PySide6.QtCore import QTimer, QUrl
from PySide6.QtGui import QDesktopServices
import datetime

from PySide6.QtWidgets import QCheckBox, QGroupBox, QHBoxLayout, QLineEdit, QPushButton, QVBoxLayout, QWidget

from .. import cloud, pro_pack, upgrades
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
        self._installer = None                       # the running Pro Pack install window
        self.run_process = lambda cmd: subprocess.Popen(          # replaceable in tests
            cmd, creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0))
        frame, lay = page_frame("Upgrades", "Better twin quality from powerful cloud servers - works on any laptop.")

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

        self.cloud = {}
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
        self.code_msg = ""
        self.groups = {"hw": g1, "pro": g2}
        # the seller's switch for the local Pro option (off = customers only see Cloud)
        self.show_pro_chk = QCheckBox("Show the Pro option (uses this computer's own NVIDIA graphics card)")
        self.show_pro_chk.setChecked(bool(getattr(self.st.settings, "show_pro_upgrade", False)))
        self.show_pro_chk.toggled.connect(self._toggle_pro)
        lay.addWidget(self.show_pro_chk)
        lay.addStretch()
        QVBoxLayout(self).addWidget(frame)
        self.layout().setContentsMargins(0, 0, 0, 0)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._poll_test)
        self.install_timer = QTimer(self)
        self.install_timer.timeout.connect(self._poll_install)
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

    def refresh(self, recheck: bool = False) -> None:
        if recheck:
            self.pro = self.st.pro_check(refresh=True)
        st, pro = self.st, self.pro
        engine = st.chosen_engine()
        title = ENGINES[engine].title if engine in ENGINES else engine
        running = st.pipeline.stats.engine if st.pipeline else None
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
        if self._installer is not None:
            txt = ("Installing the Pro Pack in the separate window… It downloads about 3 GB, so it can take "
                   "10-40 minutes. MirrorCall tests it here as soon as it finishes.")
            btn, enabled = "Installing…", False
        elif self._testing == "liveportrait":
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
                  _c("Install the Pro Pack (about 3 GB download, 10 GB free disk needed). MirrorCall then tests it "
                     "here and switches it on only if it is smooth.", MUTED)
            if self._install_note:
                txt += "<br>" + _c(self._install_note, WARN)
            btn, enabled = "Install Pro Pack", True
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
        self.cloud["cloud_body"][0].setText(
            "Head, body and hands move like you. Uses the most powerful servers, so it costs more per hour - "
            "made for companies. Early access: set up after a test with your own photo."
            "<br>" + safe)
        show_pro = bool(getattr(self.st.settings, "show_pro_upgrade", False))
        self.groups["pro"].setVisible(show_pro)
        self.groups["hw"].setVisible(show_pro)

    def _refresh_cloud_face(self, safe: str) -> None:
        about = ("Your face and head move like you, photo-real. It runs on a powerful rented graphics server, "
                 "so it works on any laptop. Needs good internet (Wi-Fi or strong 4G/5G). Priced per hour of use.")
        code = cloud.load_code()
        test = upgrades.saved_tests(self.st.settings).get("cloud_face")
        lbl, req = self.cloud["cloud_face"]
        extra = ("<br>" + self.code_msg) if self.code_msg else ""
        if self._testing == "cloud_face":
            lbl.setText("Testing your Cloud Face connection… (about 10 seconds)")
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
            lbl.setText(_c(f"✓ Cloud Face is active for {code.customer}. {test['message']}", GOOD) + "<br>"
                        + _c("It is used automatically in your calls. If the internet drops, MirrorCall "
                             "switches to Standard by itself.", MUTED) + extra)
            show_req, show_code, show_actions = False, False, True
        elif test:
            lbl.setText(_c(f"Your access code is saved, but the connection test did not pass: {test['message']}", WARN)
                        + "<br>" + _c("Standard is used until a test passes.", MUTED) + extra)
            show_req, show_code, show_actions = False, False, True
        else:
            lbl.setText("Your access code is saved. Run the connection test to switch Cloud Face on." + extra)
            show_req, show_code, show_actions = False, False, True
        req.setVisible(show_req)
        self.code_row.setVisible(show_code)
        self.face_actions.setVisible(show_actions)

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
        self.start_cloud_test()

    def remove_code(self) -> None:
        cloud.forget_code()
        self._forget_test("cloud_face")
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
        self._testing, self._test_result = "cloud_face", None
        self.code_msg = ""
        self.refresh()

        def work():
            self._test_result = upgrades.test_cloud_face()

        threading.Thread(target=work, daemon=True).start()
        self.timer.start(300)

    # ---------- actions ----------
    def request(self, kind: str) -> None:
        self.open_url(upgrades.request_link(self.st.settings.upgrade_contact, kind, self.st.hw, self.pro))

    _install_note = ""

    def _toggle_pro(self, on: bool) -> None:
        self.st.settings.show_pro_upgrade = bool(on)
        self.st.settings.save()
        self.refresh()

    def pro_action(self) -> None:
        if self.pro_installed:
            self.start_test("liveportrait")
        else:
            self.start_install()

    def start_install(self) -> None:
        if self.st.session_running:
            self.pro_lbl.setText(_c("Stop the live session first, then install.", WARN))
            return
        pro_pack.server().stop()                     # its files are replaced by the install
        try:
            self._installer = self.run_process(pro_pack.install_command())
        except OSError as e:
            self._install_note = f"Could not start the installer: {e}"
            self.refresh()
            return
        self._install_note = ""
        self.refresh()
        self.install_timer.start(2000)

    def _poll_install(self) -> None:
        p = self._installer
        if p is None:
            self.install_timer.stop()
            return
        if p.poll() is None:
            return                                   # still installing
        self.install_timer.stop()
        self._installer = None
        if p.returncode == 0 and self.pro_installed:
            self.refresh()
            self.start_test("liveportrait")          # installed: prove it is smooth here first
        else:
            self._install_note = ("The Pro Pack install did not finish. The window showed why; "
                                  "you can try again. Standard and Cloud still work.")
            self.refresh()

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
        gpu = "" if self._test_result.engine == "cloud_face" else self.st.gpu_key
        upgrades.save_test(self.st.settings, self._test_result, gpu)
        self.st.settings.save()
        self._testing = None
        self.refresh()
        self.on_change()
