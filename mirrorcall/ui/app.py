"""Main window and app start-up."""
from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler

from PySide6.QtWidgets import (QApplication, QHBoxLayout, QListWidget, QMainWindow, QMessageBox,
                               QStackedWidget, QVBoxLayout, QWidget)

from .. import APP_NAME, __version__, account, licence
from ..paths import log_file
from .activate import LicenceWatcher, ensure_access
from .pages import DashboardPage, LivePage, SettingsPage, StudioPage
from .state import AppState
from .updatebar import UpdateBar
from .upgradespage import UpgradesPage
from .widgets import apply_theme, label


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
                           ("Full Look", self.upgrades), ("Live Session", self.live),
                           ("Settings", self.settings_page)]:
            self.nav.addItem(name)
            self.stack.addWidget(page)
        self.nav.currentRowChanged.connect(self.stack.setCurrentIndex)
        self.nav.setCurrentRow(0 if st.settings.active_profile else 1)
        h.addWidget(side)
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.setSpacing(0)
        self.update_bar = UpdateBar(st, self)
        rv.addWidget(self.update_bar)
        rv.addWidget(self.stack, 1)
        h.addWidget(right, 1)
        self.settings_page.attach_updates(self.update_bar)
        self.setCentralWidget(root)
        self._start_camera()

    def _start_camera(self):
        """Add "MirrorCall Camera" to Windows while MirrorCall is open, so call apps list it even
        before a session starts (it shows a waiting picture until then)."""
        if not self.st.settings.virtual_camera:
            return
        import threading

        from ..mirror_camera import get_camera
        threading.Thread(target=get_camera().start, name="mirrorcall-camera-start", daemon=True).start()

    def changed(self):
        self.dashboard.refresh()
        self.upgrades.refresh()
        self.studio.refresh_list()

    def closeEvent(self, e):
        self.studio.shutdown()
        self.st.stop_session()
        self.st.settings.save()
        from ..mirror_camera import shutdown_camera
        shutdown_camera()
        e.accept()


def run() -> int:
    setup_logging()
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    apply_theme(app)
    access = ensure_access()
    if access is None:
        return 0
    lic = access.lic
    try:
        st = AppState()
    except Exception as e:
        logging.exception("Start-up failed")
        QMessageBox.critical(None, APP_NAME, f"MirrorCall could not start:\n{e}")
        return 1
    w = MainWindow(st)
    w.show()
    if lic is not None:
        left = lic.days_left(licence.best_now(licence.load_state()))
        if left is not None and left <= 7:
            QMessageBox.information(w, APP_NAME, f"Your MirrorCall key ends on {lic.ends_text()} "
                                    f"({left} day{'s' if left != 1 else ''} left). Ask your seller for a new key.")
    watcher = LicenceWatcher(w)                       # lives as long as the window
    w.update_bar.check_now_and_then()

    def stop(reason: str):
        QMessageBox.warning(w, APP_NAME, reason)
        w.close()
    watcher.stop.connect(stop)
    if lic is not None:
        licence.check_online_in_background(lic, watcher.stop.emit)
    else:                                             # account: the owner can pause it on the website
        account.watch_in_background(watcher.stop.emit)
    return app.exec()
