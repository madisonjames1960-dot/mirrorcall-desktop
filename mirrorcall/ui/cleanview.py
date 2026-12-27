"""Clean view: your whole look on the full screen, with nothing else on it (like the website studio).
Click anywhere or press Esc to go back."""
from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from .widgets import to_pixmap


class CleanView(QWidget):
    def __init__(self, st, parent=None):
        super().__init__(parent, Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint)
        self.st = st
        self.setWindowTitle("MirrorCall - Clean view")
        self.setStyleSheet("background: #000000;")
        self.setCursor(Qt.CursorShape.BlankCursor)
        self.pic = QLabel()
        self.pic.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.hint = QLabel("Click anywhere or press Esc to leave full screen", self)
        self.hint.setStyleSheet("color: #C8CCD6; background: rgba(0,0,0,150); padding: 8px 14px; border-radius: 8px;")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.pic)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(33)
        QTimer.singleShot(2500, self.hint.hide)
        self._last = None

    def showEvent(self, e):
        super().showEvent(e)
        self.hint.adjustSize()
        self.hint.move((self.width() - self.hint.width()) // 2, 24)

    def tick(self):
        p = self.st.pipeline
        if p is None:
            return
        out, _, _ = p.latest()
        if out is not None and out is not self._last:
            self._last = out
            self.pic.setPixmap(to_pixmap(out, self.width(), self.height()))

    def mousePressEvent(self, e):
        self.close()

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key.Key_Escape, Qt.Key.Key_Space, Qt.Key.Key_Return):
            self.close()
        else:
            super().keyPressEvent(e)

    def closeEvent(self, e):
        self.timer.stop()
        super().closeEvent(e)
