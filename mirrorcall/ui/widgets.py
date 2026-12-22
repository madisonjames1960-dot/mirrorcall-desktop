"""Shared UI helpers and the app's look."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage, QPalette, QPixmap
from PySide6.QtWidgets import QFrame, QLabel, QSizePolicy, QVBoxLayout

STYLE = """
* { font-family: 'Segoe UI', 'Inter', sans-serif; font-size: 10pt; color: #E6E8EE; }
QMainWindow, QWidget#page { background: #0F1117; }
QWidget#sidebar { background: #151823; }
QWidget#updatebar { background: #1B2440; border-bottom: 1px solid #4F6BFF; }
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
QPushButton#primary:disabled, QPushButton#danger:disabled { background: #1A1E2B; border: 1px solid #252B3D;
    color: #5D6476; }
QComboBox, QLineEdit, QSpinBox { background: #1A1E2B; border: 1px solid #343C55; border-radius: 6px; padding: 6px; }
QCheckBox { spacing: 8px; }
QSlider::groove:horizontal { height: 6px; background: #2A3046; border-radius: 3px; }
QSlider::handle:horizontal { background: #4F6BFF; width: 16px; margin: -6px 0; border-radius: 8px; }
QLabel#video { background: #07080C; border: 1px solid #252B3D; border-radius: 10px; }
QScrollArea { border: none; background: transparent; }
QTextBrowser { background: #171B27; border: 1px solid #252B3D; border-radius: 10px; padding: 8px; }
QComboBox::drop-down { border: none; width: 22px; }
QComboBox QAbstractItemView { background: #1A1E2B; color: #E6E8EE; border: 1px solid #343C55;
    selection-background-color: #2A3150; selection-color: #FFFFFF; outline: none; padding: 4px; }
QListWidget { background: #1A1E2B; border: 1px solid #343C55; border-radius: 8px; }
QListWidget::item:selected { background: #2A3150; color: #FFFFFF; }
QMenu { background: #1A1E2B; border: 1px solid #343C55; padding: 4px; }
QMenu::item { padding: 6px 18px; }
QMenu::item:selected { background: #2A3150; color: #FFFFFF; }
QToolTip { background: #1A1E2B; color: #E6E8EE; border: 1px solid #343C55; padding: 4px; }
QDialog, QMessageBox, QInputDialog, QProgressDialog, QFileDialog { background: #151823; }
QProgressBar { background: #1A1E2B; border: 1px solid #343C55; border-radius: 6px; text-align: center; }
QProgressBar::chunk { background: #4F6BFF; border-radius: 6px; }
QGroupBox { border: 1px solid #252B3D; border-radius: 10px; margin-top: 14px; padding-top: 10px; }
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 4px; color: #FFFFFF; }
QHeaderView::section { background: #1A1E2B; color: #AEB4C2; border: none; border-right: 1px solid #252B3D;
    padding: 6px; }
QTableWidget { background: #171B27; border: 1px solid #252B3D; border-radius: 8px; gridline-color: #252B3D; }
QTabBar::tab { background: #151823; color: #AEB4C2; padding: 8px 16px; border: 1px solid #252B3D;
    border-bottom: none; border-top-left-radius: 8px; border-top-right-radius: 8px; }
QTabBar::tab:selected { background: #2A3150; color: #FFFFFF; }
QTabWidget::pane { border: none; }
QScrollBar:vertical { background: #0F1117; width: 10px; margin: 0; }
QScrollBar::handle:vertical { background: #2A3046; border-radius: 5px; min-height: 30px; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; width: 0; }
"""


def apply_theme(app) -> None:
    """Dark look everywhere, including drop-down lists, menus and pop-up boxes.

    Windows draws those with its own white background unless the app sets a dark palette,
    which made light text hard to read on white."""
    app.setStyle("Fusion")
    pal = QPalette()
    dark, base, alt = QColor("#151823"), QColor("#1A1E2B"), QColor("#252B3D")
    text, muted = QColor("#E6E8EE"), QColor("#5D6476")
    for role, col in [(QPalette.ColorRole.Window, dark), (QPalette.ColorRole.WindowText, text),
                      (QPalette.ColorRole.Base, base), (QPalette.ColorRole.AlternateBase, alt),
                      (QPalette.ColorRole.Text, text), (QPalette.ColorRole.Button, alt),
                      (QPalette.ColorRole.ButtonText, text), (QPalette.ColorRole.ToolTipBase, base),
                      (QPalette.ColorRole.ToolTipText, text), (QPalette.ColorRole.PlaceholderText, QColor("#8B92A5")),
                      (QPalette.ColorRole.Highlight, QColor("#2A3150")),
                      (QPalette.ColorRole.HighlightedText, QColor("#FFFFFF")),
                      (QPalette.ColorRole.Link, QColor("#8FA2FF"))]:
        pal.setColor(role, col)
    for role in (QPalette.ColorRole.Text, QPalette.ColorRole.WindowText, QPalette.ColorRole.ButtonText):
        pal.setColor(QPalette.ColorGroup.Disabled, role, muted)
    app.setPalette(pal)
    app.setStyleSheet(STYLE)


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
