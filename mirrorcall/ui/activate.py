"""Activate screen: shown before MirrorCall opens when this computer has no working key."""
from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QObject, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QGuiApplication
from PySide6.QtWidgets import (QDialog, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QVBoxLayout)

from .. import APP_NAME, licence
from .widgets import label


class ActivateDialog(QDialog):
    def __init__(self, reason: str = "", parent=None):
        super().__init__(parent)
        self.lic: Optional[licence.Licence] = None
        self.code = licence.computer_code()
        self.setWindowTitle(f"Activate {APP_NAME}")
        self.setMinimumWidth(560)
        v = QVBoxLayout(self)
        v.setContentsMargins(24, 22, 24, 22)
        v.setSpacing(10)
        v.addWidget(label(f"Activate {APP_NAME}", "h1"))
        v.addWidget(label("MirrorCall needs a key made for this computer.", "muted"))
        self.reason_lbl = label(reason, "bad")
        self.reason_lbl.setVisible(bool(reason))
        v.addWidget(self.reason_lbl)

        v.addWidget(label("1. Send your computer code to your MirrorCall seller", "h2"))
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

        v.addWidget(label("2. Paste the key you get back", "h2"))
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


def ensure_licence(parent=None) -> Optional[licence.Licence]:
    """The working key for this computer, asking for one if needed. None = the person closed it."""
    try:
        return licence.current()
    except licence.LicenceError as e:
        reason = str(e)
    dlg = ActivateDialog(reason, parent)
    return dlg.lic if dlg.exec() == QDialog.DialogCode.Accepted else None


class LicenceWatcher(QObject):
    """Carries the online check's answer from its background thread to the window."""
    stop = Signal(str)
