"""Main window and app start-up."""
from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler

from PySide6.QtWidgets import (QApplication, QHBoxLayout, QListWidget, QMainWindow, QMessageBox,
                               QStackedWidget, QVBoxLayout, QWidget)

from .. import APP_NAME, __version__
from ..paths import log_file
from .pages import DashboardPage, LivePage, SettingsPage, StudioPage
from .state import AppState
from .upgradespage import UpgradesPage
from .widgets import STYLE, label


def setup_logging():
    handler = RotatingFileHandler(log_file(), maxBytes=1_000_000, backupCount=2, encoding="utf-8")
    handlers = [handler]
    if sys.stderr is not None:  # the packaged .exe has no console
        handlers.append(logging.StreamHandler())
    logging.basicConfig(level=logging.INFO, handlers=handlers,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")


class MainWindow(QMainWindow):
    def __init__(self, st: AppState):
        super().__init__()
        self.st = st
        self.setWindowTitle(f"{APP_NAME} {__version__}")
        self.resize(1280, 820)
        root = QWidget()
        h = QHBoxLayout(root)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)
        side = QWidget()
        side.setObjectName("sidebar")
        side.setFixedWidth(210)
        sv = QVBoxLayout(side)
        sv.setContentsMargins(0, 0, 0, 12)
        sv.addWidget(label(APP_NAME, "brand"))
        self.nav = QListWidget()
        self.nav.setObjectName("nav")
        sv.addWidget(self.nav)
        sv.addWidget(label(f"  Version {__version__}", "muted"))
        self.stack = QStackedWidget()
        self.dashboard = DashboardPage(st)
        self.studio = StudioPage(st, self.changed)
        self.live = LivePage(st, self.changed)
        self.settings_page = SettingsPage(st, self.changed)
        self.upgrades = UpgradesPage(st, self.changed)
        for name, page in [("Dashboard", self.dashboard), ("Twin Studio", self.studio),
                           ("Live Session", self.live), ("Upgrades", self.upgrades), ("Settings", self.settings_page)]:
            self.nav.addItem(name)
            self.stack.addWidget(page)
        self.nav.currentRowChanged.connect(self.stack.setCurrentIndex)
        self.nav.setCurrentRow(0 if st.settings.active_profile else 1)
        h.addWidget(side)
        h.addWidget(self.stack, 1)
        self.setCentralWidget(root)

    def changed(self):
        self.dashboard.refresh()
        self.upgrades.refresh()
        self.studio.refresh_list()

    def closeEvent(self, e):
        self.studio.shutdown()
        self.st.stop_session()
        self.st.settings.save()
        e.accept()


def run() -> int:
    setup_logging()
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setStyleSheet(STYLE)
    try:
        st = AppState()
    except Exception as e:
        logging.exception("Start-up failed")
        QMessageBox.critical(None, APP_NAME, f"MirrorCall could not start:\n{e}")
        return 1
    w = MainWindow(st)
    w.show()
    return app.exec()
