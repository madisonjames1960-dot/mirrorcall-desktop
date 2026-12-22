"""The update bar: shows across the top of every page when a newer MirrorCall is ready."""
from __future__ import annotations

import threading
import time

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QHBoxLayout, QMessageBox, QPushButton, QWidget

from .. import APP_NAME, updates
from .widgets import label

CHECK_EVERY_S = 6 * 3600                  # while MirrorCall stays open, look again every 6 hours


class _Signals(QObject):
    checked = Signal(object, str)         # UpdateInfo or None, problem text
    progress = Signal(int, int)
    downloaded = Signal(object, str)      # installer path or None, problem text


class UpdateBar(QWidget):
    def __init__(self, st, window):
        super().__init__()
        self.st, self.window = st, window
        self.setObjectName("updatebar")
        self.info = None
        self.busy = False
        self.listeners = []               # the Settings page shows the same news
        h = QHBoxLayout(self)
        h.setContentsMargins(16, 8, 16, 8)
        self.text = label("")
        self.btn = QPushButton("Update now")
        self.btn.setObjectName("primary")
        self.btn.clicked.connect(self.update_now)
        h.addWidget(self.text, 1)
        h.addWidget(self.btn)
        self.sig = _Signals()
        self.sig.checked.connect(self._checked)
        self.sig.progress.connect(self._progress)
        self.sig.downloaded.connect(self._downloaded)
        self.hide()

    # --- checking ---
    def check(self, quiet: bool = True) -> None:
        if self.busy:
            return
        self.busy = True
        self._tell("Checking for updates...")

        def work():
            try:
                info, problem = updates.check(), ""
            except updates.UpdateError as e:
                info, problem = None, str(e)
            self.sig.checked.emit(info, problem)
        threading.Thread(target=work, daemon=True, name="update-check").start()

    def check_now_and_then(self) -> None:
        last = updates.last_check().get("at", 0)
        if time.time() - last > 60:       # on every start, but not twice in a minute
            self.check()

    def _checked(self, info, problem: str) -> None:
        self.busy = False
        self.info = info
        updates.remember({"newest": info.version if info else updates.current_version(), "problem": problem})
        if info is not None:
            self.text.setText(f"MirrorCall {info.version} is ready ({info.size_mb} MB). "
                              f"Your key, twins and settings stay as they are.")
            self.btn.setEnabled(True)
            self.btn.setText("Update now")
            self.show()
            self._tell(f"MirrorCall {info.version} is ready. Press Update now at the top.")
        else:
            self.hide()
            self._tell(problem or f"You have the newest version ({updates.current_version()}).")

    def _tell(self, text: str) -> None:
        for f in self.listeners:
            try:
                f(text)
            except RuntimeError:
                pass

    # --- updating ---
    def update_now(self) -> None:
        if self.info is None or self.busy:
            return
        if self.st.pipeline is not None and self.st.session_running:
            QMessageBox.information(self, APP_NAME, "End your call first, then press Update now.")
            return
        self.busy = True
        self.btn.setEnabled(False)
        info = self.info
        self.text.setText(f"Downloading MirrorCall {info.version}...")

        def work():
            try:
                updates.clean_old_downloads()
                path = updates.download(info, lambda got, total: self.sig.progress.emit(got, total))
                self.sig.downloaded.emit(path, "")
            except updates.UpdateError as e:
                self.sig.downloaded.emit(None, str(e))
        threading.Thread(target=work, daemon=True, name="update-download").start()

    def _progress(self, got: int, total: int) -> None:
        pct = int(got * 100 / total) if total else 0
        self.text.setText(f"Downloading MirrorCall {self.info.version}... {pct}%")

    def _downloaded(self, path, problem: str) -> None:
        if path is None:
            self.busy = False
            self.btn.setEnabled(True)
            self.btn.setText("Try again")
            self.text.setText(problem)
            return
        self.text.setText("Checked. Installing now: Windows will ask for permission, then MirrorCall reopens.")
        try:
            updates.run_installer(path, relaunch=True)
        except updates.UpdateError as e:
            self.busy = False
            self.btn.setEnabled(True)
            self.btn.setText("Update now")
            self.text.setText(str(e))
            return
        self.window.close()               # the installer replaces the files and opens MirrorCall again
