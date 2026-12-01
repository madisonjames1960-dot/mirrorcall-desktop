"""The one-click "Start call" button: twin on -> invite link -> host page open -> link copied."""
from __future__ import annotations

import threading
from typing import Callable, Optional

from PySide6.QtCore import QTimer, QUrl, Qt
from PySide6.QtGui import QDesktopServices, QGuiApplication
from PySide6.QtWidgets import QInputDialog, QLineEdit, QMessageBox, QProgressDialog, QPushButton, QWidget

from .. import APP_NAME, calls
from ..compositor import clean_tag
from .state import AppState


def open_url(url: str) -> None:
    QDesktopServices.openUrl(QUrl(url))


class StartCall:
    def __init__(self, st: AppState, parent: QWidget, on_change: Callable[[], None]):
        self.st = st
        self.parent = parent
        self.on_change = on_change
        self._busy = False
        self.open_url = open_url          # replaceable in tests
        self.ask = True                   # show dialogs (tests switch this off)
        self.last_invite: Optional[str] = None
        self.last_error: Optional[str] = None

    def button(self, text: str = "📞  Start call") -> QPushButton:
        b = QPushButton(text)
        b.setObjectName("primary")
        b.setToolTip("Turns on your twin, creates an invite link, opens your host page and copies the link.")
        b.clicked.connect(self.start)
        return b

    # ---------- flow ----------
    def _info(self, text: str, warn: bool = False) -> None:
        self.last_error = text if warn else self.last_error
        if self.ask:
            (QMessageBox.warning if warn else QMessageBox.information)(self.parent, APP_NAME, text)

    def _host_key(self) -> Optional[str]:
        key = calls.load_host_key()
        if key:
            return key
        if not self.ask:
            return None
        text, ok = QInputDialog.getText(
            self.parent, APP_NAME,
            "Paste your host key (one time only - it is saved encrypted on this computer):",
            QLineEdit.EchoMode.Password)
        if not ok or not text.strip():
            return None
        try:
            calls.save_host_key(text)
        except calls.CallError as e:
            self._info(str(e), warn=True)
            return None
        return text.strip()

    def start(self) -> None:
        if self._busy:
            return
        st = self.st
        prof = st.active_profile()
        if prof is None:
            self._info("Create or select a twin in Twin Studio first.", warn=True)
            return
        try:
            server = calls.clean_server(st.settings.call_server)
        except calls.CallError as e:
            self._info(str(e), warn=True)
            return
        key = self._host_key()
        if not key:
            return
        # 1) twin on
        if not st.session_running:
            msg = st.start_session()
            if st.pipeline is None:
                self._info(msg or "Could not start your twin.", warn=True)
                return
            if msg:
                self._info(f"Your twin is on, but the voice routing did not start: {msg}\n"
                           "Your guest will hear your normal microphone instead.")
            self.on_change()
        name = (prof[3].get("consent", {}) or {}).get("full_name") or prof[3].get("name") or "MirrorCall host"
        tag = clean_tag(st.settings.disclosure_text)

        # 2) invite link (in the background: a free server may need a minute to wake up)
        self._busy = True
        result: dict = {}

        def work():
            try:
                result["room"] = calls.create_room(server, key, name, tag)
            except calls.CallError as e:
                result["error"] = str(e)
            except Exception as e:  # never crash the app
                result["error"] = f"Unexpected problem: {e}"

        threading.Thread(target=work, daemon=True).start()
        progress = None
        if self.ask:
            progress = QProgressDialog("Creating your call…\n(If the call server was asleep, this can take up "
                                       "to a minute.)", None, 0, 0, self.parent)
            progress.setWindowTitle(APP_NAME)
            progress.setWindowModality(Qt.WindowModality.WindowModal)
            progress.setMinimumDuration(400)
        timer = QTimer(self.parent)

        def poll():
            if not result:
                return
            timer.stop()
            if progress:
                progress.close()
            self._busy = False
            if "error" in result:
                if "host key" in result["error"]:
                    calls.forget_host_key()   # ask again next time
                self._info(result["error"], warn=True)
                return
            self._finish(server, key, result["room"], name, tag)

        timer.timeout.connect(poll)
        timer.start(200)

    def _finish(self, server: str, key: str, room: dict, name: str, tag: str) -> None:
        invite = calls.invite_url(server, room)
        self.last_invite = invite
        QGuiApplication.clipboard().setText(calls.invite_message(invite))
        # 3) host page opens already attached to this call, using the twin camera
        self.open_url(calls.host_page_url(server, key, room, name, tag))
        self.on_change()
        if not self.ask:
            return
        box = QMessageBox(self.parent)
        box.setWindowTitle(APP_NAME)
        box.setIcon(QMessageBox.Icon.Information)
        box.setText("<b>Your call is ready</b>")
        box.setInformativeText(
            "✓ Your twin is on<br>✓ Your host page opened in the browser<br>"
            f"✓ Invite link copied:<br><b>{invite}</b><br><br>"
            "Paste it in WhatsApp, or click <b>Send on WhatsApp</b>.<br>"
            "<span style='color:#9aa3b2'>First time only: allow the camera in the browser.</span>")
        wa = box.addButton("Send on WhatsApp", QMessageBox.ButtonRole.ActionRole)
        box.addButton(QMessageBox.StandardButton.Ok)
        box.exec()
        if box.clickedButton() is wa:
            self.open_url(calls.whatsapp_url(invite))
