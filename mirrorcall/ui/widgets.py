"""Shared UI helpers and the app's look."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QFrame, QLabel, QSizePolicy, QVBoxLayout

STYLE = """
* { font-family: 'Segoe UI', 'Inter', sans-serif; font-size: 10pt; color: #E6E8EE; }
QMainWindow, QWidget#page { background: #0F1117; }
QWidget#sidebar { background: #151823; }
QListWidget#nav { background: transparent; border: none; outline: none; }
QListWidget#nav::item { padding: 12px 18px; border-radius: 8px; margin: 2px 8px; color: #AEB4C2; }
QListWidget#nav::item:selected { background: #2A3150; color: #FFFFFF; }
QListWidget#nav::item:hover { background: #1E2335; }
QLabel#brand { font-size: 15pt; font-weight: 700; color: #FFFFFF; padding: 18px; }
QLabel#h1 { font-size: 16pt; font-weight: 600; color: #FFFFFF; }
QLabel#h2 { font-size: 11pt; font-weight: 600; color: #FFFFFF; }
QLabel#muted { color: #8B92A5; }
QLabel#warn { color: #FFC66D; }
QLabel#bad { color: #FF7B7B; }
QLabel#good { color: #6EE7A8; }
QFrame#card { background: #171B27; border: 1px solid #252B3D; border-radius: 12px; }
QLabel#cardTitle { color: #8B92A5; font-size: 9pt; }
QLabel#cardValue { color: #FFFFFF; font-size: 12pt; font-weight: 600; }
QPushButton { background: #252B3D; border: 1px solid #343C55; border-radius: 8px; padding: 8px 14px; }
QPushButton:hover { background: #2E3550; }
QPushButton:disabled { color: #5D6476; background: #1A1E2B; }
QPushButton#primary { background: #4F6BFF; border: none; color: white; font-weight: 600; }
QPushButton#primary:hover { background: #6680FF; }
QPushButton#danger { background: #4A1E26; border: 1px solid #7A2E3B; color: #FFB3BE; }
QComboBox, QLineEdit, QSpinBox { background: #1A1E2B; border: 1px solid #343C55; border-radius: 6px; padding: 6px; }
QCheckBox { spacing: 8px; }
QSlider::groove:horizontal { height: 6px; background: #2A3046; border-radius: 3px; }
QSlider::handle:horizontal { background: #4F6BFF; width: 16px; margin: -6px 0; border-radius: 8px; }
QLabel#video { background: #07080C; border: 1px solid #252B3D; border-radius: 10px; }
QScrollArea { border: none; background: transparent; }
QTextBrowser { background: #171B27; border: 1px solid #252B3D; border-radius: 10px; padding: 8px; }
"""


def to_pixmap(rgb: np.ndarray, max_w: int, max_h: int) -> QPixmap:
    rgb = np.ascontiguousarray(rgb)
    h, w = rgb.shape[:2]
    img = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(img).scaled(max_w, max_h, Qt.AspectRatioMode.KeepAspectRatio,
                                         Qt.TransformationMode.SmoothTransformation)


class Card(QFrame):
    def __init__(self, title: str, value: str = "-"):
        super().__init__()
        self.setObjectName("card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        t = QLabel(title)
        t.setObjectName("cardTitle")
        self.value = QLabel(value)
        self.value.setObjectName("cardValue")
        self.value.setWordWrap(True)
        lay.addWidget(t)
        lay.addWidget(self.value)

    def set(self, text: str, state: str = "") -> None:
        self.value.setText(text)
        color = {"good": "#6EE7A8", "warn": "#FFC66D", "bad": "#FF7B7B"}.get(state, "#FFFFFF")
        self.value.setStyleSheet(f"color: {color};")


class VideoView(QLabel):
    def __init__(self, placeholder: str, min_w: int = 320, min_h: int = 180):
        super().__init__(placeholder)
        self.setObjectName("video")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(min_w, min_h)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._placeholder = placeholder

    def show_frame(self, rgb) -> None:
        if rgb is None:
            return
        self.setPixmap(to_pixmap(rgb, self.width() - 4, self.height() - 4))

    def clear_frame(self) -> None:
        self.clear()
        self.setText(self._placeholder)


def label(text: str, kind: str = "") -> QLabel:
    l = QLabel(text)
    if kind:
        l.setObjectName(kind)
    l.setWordWrap(True)
    return l
