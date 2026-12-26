"""Activate screen: shown before MirrorCall opens when this computer has no working access.

Two ways in: sign in with your mirrorcall.site account (the owner approves it on the website), or a
MirrorCall key made for this computer (the older way, still works).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from PySide6.QtCore import QObject, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QGuiApplication
from PySide6.QtWidgets import (QApplication, QDialog, QFrame, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit,
                               QPushButton, QVBoxLayout)

from .. import APP_NAME, account, licence
from .widgets import label


@dataclass
class Access:
    kind: str                                   # "account" or "key"
    lic: Optional[licence.Licence] = None
    user: Optional[account.User] = None


class SignInBox(QFrame):
    """Email + password for the mirrorcall.site account. on_done(user) runs when it's approved."""

    def __init__(self, on_done, parent=None):
        super().__init__(parent)
        self.on_done = on_done
        self.user: Optional[account.User] = None
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        self.email_edit = QLineEdit()
        self.email_edit.setPlaceholderText("Email")
        v.addWidget(self.email_edit)
        self.pw_edit = QLineEdit()
        self.pw_edit.setPlaceholderText("Password")
        self.pw_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.pw_edit.returnPressed.connect(self.try_sign_in)
        v.addWidget(self.pw_edit)
        row = QHBoxLayout()
        self.signin_btn = QPushButton("Sign in")
        self.signin_btn.setObjectName("primary")
        self.signin_btn.clicked.connect(self.try_sign_in)
        self.signup_btn = QPushButton("Create an account")
        self.signup_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(account.site() + "/signup")))
        row.addWidget(self.signin_btn)
        row.addWidget(self.signup_btn)
        row.addStretch()
        v.addLayout(row)
        self.msg_lbl = label("", "bad")
        self.msg_lbl.setWordWrap(True)
        v.addWidget(self.msg_lbl)
        cached = account.cached_user()
        if cached:
            self.email_edit.setText(cached.email)

    def try_sign_in(self):
        self.msg_lbl.setObjectName("muted")
        self.msg_lbl.setText("Signing in...")
        self.signin_btn.setEnabled(False)
        QApplication.processEvents()
        try:
            user = account.sign_in(self.email_edit.text(), self.pw_edit.text())
        except account.AccountError as e:
            self._say(str(e), "bad")
            return
        finally:
            self.signin_btn.setEnabled(True)
        self.pw_edit.clear()
        self.user = user
        if not user.approved:
            self._say(user.why_not(), "warn")
            return
        from ..engines import full_look
        try:
            full_look.set_platform("minutes")          # Full Look uses your account's minutes from now on
        except Exception:
            pass
        self._say(f"Signed in as {user.name or user.email}.", "good")
        self.on_done(user)

    def _say(self, text: str, kind: str):
        self.msg_lbl.setObjectName(kind)
        self.msg_lbl.style().unpolish(self.msg_lbl)
        self.msg_lbl.style().polish(self.msg_lbl)
        self.msg_lbl.setText(text)


class ActivateDialog(QDialog):
    def __init__(self, reason: str = "", parent=None):
        super().__init__(parent)
        self.lic: Optional[licence.Licence] = None
        self.user: Optional[account.User] = None
        self.code = licence.computer_code()
        self.setWindowTitle(f"Open {APP_NAME}")
        self.setMinimumWidth(560)
        v = QVBoxLayout(self)
        v.setContentsMargins(24, 22, 24, 22)
        v.setSpacing(10)
        v.addWidget(label(f"Open {APP_NAME}", "h1"))
        self.reason_lbl = label(reason, "bad")
        self.reason_lbl.setWordWrap(True)
        self.reason_lbl.setVisible(bool(reason))
        v.addWidget(self.reason_lbl)

        v.addWidget(label("Sign in with your MirrorCall account", "h2"))
        v.addWidget(label("Use the same email and password as on mirrorcall.site. "
                          "The owner approves your account there.", "muted"))
        self.signin = SignInBox(self._signed_in, self)
        v.addWidget(self.signin)

        v.addWidget(label("Or use a MirrorCall key", "h2"))
        v.addWidget(label("1. Send your computer code to your MirrorCall seller", "muted"))
        self.code_lbl = QLabel(self.code)
        self.code_lbl.setObjectName("cardValue")
        self.code_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        v.addWidget(self.code_lbl)
        row = QHBoxLayout()
        self.copy_btn = QPushButton("Copy code")
        self.copy_btn.clicked.connect(self.copy_code)
        self.wa_btn = QPushButton("Send on WhatsApp")
        self.wa_btn.clicked.connect(self.send_whatsapp)
        row.addWidget(self.copy_btn)
        row.addWidget(self.wa_btn)
        row.addStretch()
        v.addLayout(row)

        v.addWidget(label("2. Paste the key you get back", "muted"))
        self.key_edit = QPlainTextEdit()
        self.key_edit.setPlaceholderText("MCK1....")
        self.key_edit.setFixedHeight(80)
        v.addWidget(self.key_edit)
        self.msg_lbl = label("", "bad")
        v.addWidget(self.msg_lbl)
        row2 = QHBoxLayout()
        row2.addStretch()
        close = QPushButton("Close")
        close.clicked.connect(self.reject)
        self.activate_btn = QPushButton("Activate")
        self.activate_btn.setObjectName("primary")
        self.activate_btn.clicked.connect(self.try_activate)
        row2.addWidget(close)
        row2.addWidget(self.activate_btn)
        v.addLayout(row2)

    def copy_code(self):
        QGuiApplication.clipboard().setText(self.code)
        self.copy_btn.setText("Copied ✓")

    def send_whatsapp(self):
        QDesktopServices.openUrl(QUrl(licence.whatsapp_link(self.code)))

    def try_activate(self):
        try:
            self.lic = licence.activate(self.key_edit.toPlainText())
        except licence.LicenceError as e:
            self.msg_lbl.setText(str(e))
            return
        self.accept()

    def _signed_in(self, user: account.User):
        self.user = user
        self.accept()

    @property
    def access(self) -> Optional[Access]:
        if self.user is not None:
            return Access("account", user=self.user)
        if self.lic is not None:
            return Access("key", lic=self.lic)
        return None


def current_access(timeout: float = 15.0):
    """(Access, None) if MirrorCall may open now, else (None, reason to show)."""
    reasons = []
    try:
        return Access("key", lic=licence.current()), None
    except licence.LicenceError as e:
        if str(e) and licence.load_state().get("key"):
            reasons.append(str(e))
    if account.signed_in():
        try:
            return Access("account", user=account.check_access(timeout=timeout)), None
        except account.AccountError as e:
            reasons.insert(0, str(e))
    return None, " ".join(r for r in reasons if r)


def ensure_access(parent=None) -> Optional[Access]:
    """How MirrorCall may open on this computer, asking if needed. None = the person closed it."""
    acc, reason = current_access()
    if acc is not None:
        return acc
    dlg = ActivateDialog(reason, parent)
    return dlg.access if dlg.exec() == QDialog.DialogCode.Accepted else None


def ensure_licence(parent=None) -> Optional[licence.Licence]:
    """Older name, kept for anything that still asks for a key only."""
    try:
        return licence.current()
    except licence.LicenceError as e:
        reason = str(e)
    dlg = ActivateDialog(reason, parent)
    return dlg.lic if dlg.exec() == QDialog.DialogCode.Accepted else None


class LicenceWatcher(QObject):
    """Carries the online check's answer from its background thread to the window."""
    stop = Signal(str)
