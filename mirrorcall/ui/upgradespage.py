"""Full Look page: connect Xmax or Decart, test it, and it is used in your calls.

Three steps: pick the platform, paste your key, Save and test. Full Look is used in calls only after the
test passed (same code path as a call).
"""
from __future__ import annotations

import threading

from PySide6.QtCore import QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QComboBox, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QPushButton, QVBoxLayout,
                               QWidget)

from .. import upgrades
from ..engines import full_look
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
        frame, lay = page_frame("Full Look", "Your camera is redrawn live as the person in your photo.")

        g6 = QGroupBox("Set up")
        l6 = QVBoxLayout(g6)
        prow = QHBoxLayout()
        self.platform_title = label("Platform:")
        prow.addWidget(self.platform_title)
        self.platform_box = QComboBox()
        self._platform_ids = self.visible_platforms()
        for pid in self._platform_ids:
            self.platform_box.addItem(full_look.PLATFORMS[pid].title)
        cur = full_look.current_platform()
        self.platform_box.setCurrentIndex(self._platform_ids.index(cur) if cur in self._platform_ids else 0)
        self.platform_box.currentIndexChanged.connect(self.platform_changed)
        prow.addWidget(self.platform_box, 1)
        self.model_lbl = label("Model:")
        prow.addWidget(self.model_lbl)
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
        self.decart_save.setObjectName("primary")
        self.decart_save.clicked.connect(self.save_decart_key)
        self.decart_forget = QPushButton("Remove key")
        self.decart_forget.clicked.connect(self.forget_decart_key)
        krow.addWidget(self.decart_edit, 1)
        krow.addWidget(self.decart_save)
        krow.addWidget(self.decart_forget)
        l6.addLayout(krow)
        trow = QHBoxLayout()
        self.full_test_btn = QPushButton("Test again")
        self.full_test_btn.clicked.connect(self.run_full_test)
        trow.addWidget(self.full_test_btn)
        self.log_btn = QPushButton("Open log")          # the details to send if the test fails
        self.log_btn.clicked.connect(self.open_log)
        self.log_btn.hide()
        trow.addWidget(self.log_btn)
        trow.addStretch()
        l6.addLayout(trow)
        self.full_lbl = label("")
        l6.addWidget(self.full_lbl)
        self.full_pic = QLabel()
        self.full_pic.setFixedSize(320, 180)
        self.full_pic.hide()
        l6.addWidget(self.full_pic)
        self.look_why = label("")                 # ready / not ready yet, in plain words
        l6.addWidget(self.look_why)
        lay.addWidget(g6)
        self.paid_lbl = label("", "muted")
        lay.addWidget(self.paid_lbl)
        self._full_testing = None
        self._full_result = None
        self.full_timer = QTimer(self)
        self.full_timer.timeout.connect(self._poll_full_test)

        lay.addStretch()
        QVBoxLayout(self).addWidget(frame)
        self.layout().setContentsMargins(0, 0, 0, 0)
        self._fill_models()
        self.refresh()

    @staticmethod
    def visible_platforms() -> list:
        """People on a MirrorCall account see only "MirrorCall minutes" (the video service's name stays with
        the owner, like on the website). Your own Xmax or Decart key stays for those with a MirrorCall key
        or an own key already saved."""
        from .. import licence
        ids = list(full_look.PLATFORMS)
        own = any(full_look.load_key(platform=p) for p in ids if p != "minutes")
        try:
            licence.current()
            keyed = True
        except Exception:
            keyed = False
        if own or keyed or full_look.current_platform() != "minutes":
            return ids
        return ["minutes"]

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

    def refresh(self) -> None:
        plat = full_look.PLATFORMS[full_look.current_platform()]
        name = plat.short
        minutes = full_look.uses_account(plat.id)
        has_key = full_look.load_key() is not None
        self.model_lbl.setVisible(not minutes)
        self.model_box.setVisible(not minutes)
        self.platform_box.setVisible(len(self._platform_ids) > 1)
        self.platform_title.setVisible(len(self._platform_ids) > 1)
        self.paid_lbl.setText(
            "Paid from the minutes on your MirrorCall account, per second while your look is on. Pick Sharp or "
            "Smooth on the Live Session page. " if minutes else
            "Paid per second, from your MirrorCall minutes or your own Xmax or Decart account. ")
        self.paid_lbl.setText(self.paid_lbl.text() + "If it drops in a call, MirrorCall holds the last picture and "
                              "reconnects. Your real face is never shown.")
        if minutes:
            from .. import account
            u = account.cached_user()
            if has_key and u:
                self.platform_lbl.setText(f"Uses the minutes on your MirrorCall account ({account.minutes_text(u.balance_seconds)} "
                                          f"left when last checked). Buy minutes from the owner.")
            else:
                self.platform_lbl.setText("Sign in with your MirrorCall account in Settings to use your minutes.")
        else:
            self.platform_lbl.setText(f"Get a key: <a href='{plat.key_page}'>{plat.key_page}</a> - {plat.price}")
        for w in (self.decart_edit, self.decart_save):
            w.setVisible(not minutes)
        self.decart_forget.setVisible(has_key and not minutes)
        self.full_test_btn.setVisible(has_key)
        self.full_test_btn.setText("Test (uses a few seconds of minutes)" if minutes else "Test again")
        self.decart_edit.setPlaceholderText(f"{name} key saved - paste a new one to replace it" if has_key
                                            else f"Paste your {name} API key")
        test = upgrades.saved_tests(self.st.settings).get("full_look")
        if self._full_testing is None:
            if not has_key:
                self.full_lbl.setText("Not signed in yet." if minutes else f"No {name} key yet.")
            elif minutes and not test:
                self.full_lbl.setText("Signed in. Press Test to check Full Look.")
            elif test:
                self.full_lbl.setText(_c("Last test: " + test.get("message", ""), GOOD if test.get("ok") else WARN))
            else:
                self.full_lbl.setText("Key saved. Press Test again.")
        from ..engines.xmax import browser_log_file
        self.log_btn.setVisible(bool(has_key and test and not test.get("ok") and browser_log_file().exists()))
        ok = "full_look" in upgrades.usable_engines(self.st.settings)
        running = self.st.pipeline is not None and self.st.session_running
        if ok:
            self.look_why.setText(_c("Ready. Full Look is used in your calls." + (" (in use now)" if running else ""),
                                     GOOD))
        elif has_key and test and self._full_testing is None:
            self.look_why.setText(_c("Not ready yet: the test has to pass first.", WARN))
        else:
            self.look_why.setText("")
        self.look_why.setVisible(bool(self.look_why.text()))

    # ---------- actions ----------
    def save_decart_key(self):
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

    def _reset_full_look(self) -> None:
        """A new platform, model or key must pass its own test before it is used in calls."""
        self._forget_full_test()
        self.st.settings.save()
        self.full_pic.hide()

    def platform_changed(self, i: int):
        full_look.set_platform(self._platform_ids[i])
        self._reset_full_look()
        self._fill_models()
        self.refresh()
        self.on_change()

    def model_changed(self, i: int):
        mid = self.model_box.itemData(i)
        try:
            full_look.set_model(mid)
        except ValueError as e:
            self.full_lbl.setText(_c(str(e), WARN))
            return
        self._reset_full_look()
        self.refresh()
        self.on_change()

    def forget_decart_key(self):
        full_look.forget_key()
        self._reset_full_look()
        self.refresh()
        self.on_change()

    def open_log(self):
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices
        from ..engines.xmax import browser_log_file
        f = browser_log_file()
        if f.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(f)))

    def run_full_test(self):
        if self._full_testing is not None:
            return
        prof = self.st.active_profile()
        ref = (prof[1], prof[2]) if prof is not None else None      # your chosen photo (else a sample)
        self._full_result = None
        self.full_lbl.setText("Testing... (up to a minute)")
        self.full_test_btn.setEnabled(False)
        self.decart_save.setEnabled(False)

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
        self.decart_save.setEnabled(True)
        res, pic = self._full_result
        upgrades.save_test(self.st.settings, res, "")
        self.st.settings.save()
        self.full_lbl.setText(_c(res.message, GOOD if res.ok else WARN))
        if pic is not None:
            from .widgets import to_pixmap
            self.full_pic.setPixmap(to_pixmap(pic, 320, 180))
            self.full_pic.show()
        self.refresh()
        self.on_change()


FullLookPage = UpgradesPage
