"""AI Avatar Engines page: set up the engines, the avatar workspace, and the provider tests.

- Engines: MirrorCall's own looks (Standard = Face Swap, Pro = Full Look) and the external avatar engines
  (LemonSlice, Anam, D-ID), each with its status, keys, capabilities, Test connection and Activate.
  An engine can only be activated after its real connection test passed. A missing key never blocks
  anything else in MirrorCall.
- Workspace: photo -> engine -> make the avatar -> live session -> type or talk -> watch -> stop.
- Provider tests: the same photo on each set-up provider, with measured numbers kept apart from
  provider-reported ones and from your own ratings.
"""
from __future__ import annotations

import threading
import time
from typing import Callable, Dict, Optional

from PySide6.QtCore import QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog,
                               QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QPushButton, QSpinBox, QTableWidget,
                               QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from .. import upgrades
from ..avatars import BUILTIN, PROVIDERS, status_of
from ..avatars import photo as aphoto
from ..avatars import testing as atest
from ..avatars.base import CONFIGURED, CONNECTED, CONNECTING, ERROR, GENERATING, ProviderError, photo_id
from ..avatars.keys import AvatarState, Credentials, masked
from .state import AppState
from .widgets import VideoView, label

GOOD, WARN, BAD, MUTED = "#6EE7A8", "#FFC66D", "#FF7B7B", "#9aa3b2"
STATUS_COLOR = {CONFIGURED: GOOD, CONNECTED: GOOD, GENERATING: GOOD, CONNECTING: WARN, ERROR: BAD}


def _c(text: str, color: str) -> str:
    return f"<span style='color:{color}'>{text}</span>"


class Job:
    """Run work off the UI thread; done(result, error) is then called ON the UI thread."""

    def __init__(self, parent: QWidget):
        self._parent = parent
        self._res = None
        self._timer = QTimer(parent)
        self._timer.timeout.connect(self._poll)
        self._done: Optional[Callable] = None
        self.busy = False

    def run(self, fn: Callable, done: Callable) -> bool:
        if self.busy:
            return False
        self.busy, self._res, self._done = True, None, done

        def work():
            try:
                self._res = (fn(), None)
            except Exception as e:
                self._res = (None, str(e))
        threading.Thread(target=work, daemon=True).start()
        self._timer.start(100)
        return True

    def _poll(self):
        if self._res is None:
            return
        self._timer.stop()
        res, self._res = self._res, None
        self.busy = False
        self._done(*res)

    def wait(self, timeout: float = 30.0) -> None:
        """For tests: let the work finish and run done()."""
        from PySide6.QtWidgets import QApplication
        t0 = time.time()
        while self.busy and time.time() - t0 < timeout:
            QApplication.processEvents()
            time.sleep(0.02)


def ask_consent(parent, provider_cls, who: str) -> bool:
    """The consent box shown before a photo is sent to a provider."""
    d = QDialog(parent)
    d.setWindowTitle(f"Send this photo to {provider_cls.title}?")
    v = QVBoxLayout(d)
    v.addWidget(label(f"<b>Your photo will be sent to {provider_cls.title}</b> ({provider_cls.uploads_to}) "
                      "to make the avatar. A face photo is personal biometric data."))
    v.addWidget(label(provider_cls.capabilities.remote_copy, "muted"))
    v.addWidget(label("MirrorCall does not save the avatar's video. Only this provider receives the photo; "
                      "no other provider gets it unless you agree for that one too.", "muted"))
    chk = QCheckBox(f"I am {who or 'the person in this photo'}, or I have their permission, and I agree to send "
                    f"this photo to {provider_cls.title}.")
    v.addWidget(chk)
    bb = QDialogButtonBox()
    ok = bb.addButton("Send photo", QDialogButtonBox.ButtonRole.AcceptRole)
    bb.addButton("Cancel", QDialogButtonBox.ButtonRole.RejectRole)
    ok.setEnabled(False)
    chk.toggled.connect(ok.setEnabled)
    bb.accepted.connect(d.accept)
    bb.rejected.connect(d.reject)
    v.addWidget(bb)
    return d.exec() == QDialog.DialogCode.Accepted and chk.isChecked()


# ------------------------------------------------------------------ shared state
class AvatarContext:
    def __init__(self, st: AppState):
        self.st = st
        self.creds = Credentials()
        self.state = AvatarState()
        self.runner = None                 # the workspace's live AvatarRunner, if any
        self.photo = None                  # (rgb, landmarks, name, source text)
        self.ask_consent = lambda parent, cls, who: ask_consent(parent, cls, who)   # replaceable in tests
        self.runner_factory = None         # replaceable in tests: (pid) -> AvatarRunner

    def make_runner(self, pid: str):
        if self.runner_factory is not None:
            return self.runner_factory(pid)
        from ..avatars.runner import AvatarRunner
        return AvatarRunner(pid, self.creds.get(pid), self.state, mic_device=self.st.settings.mic_device)

    def status(self, pid: str) -> str:
        r = self.runner
        if r is not None and r.pid == pid and r.status in (CONNECTING, CONNECTED, GENERATING, ERROR) and r.live:
            return r.status
        return status_of(pid, self.creds, self.state)

    def ready(self, pid: str) -> bool:
        t = self.state.test_result(pid)
        return status_of(pid, self.creds, self.state) == CONFIGURED and bool(t and t.get("ok"))

    def current_photo(self):
        if self.photo is not None:
            return self.photo
        prof = self.st.active_profile()
        if prof is None:
            return None
        meta = prof[3] or {}
        who = (meta.get("consent") or {}).get("full_name") or meta.get("name") or ""
        return prof[1], prof[2], who, f"Twin Studio face: {meta.get('name', '')}"

    def consent(self, parent, pid: str, jpeg: bytes) -> bool:
        ph = self.current_photo()
        pidh = photo_id(jpeg)
        if self.state.has_consent(pid, pidh):
            return True
        if not self.ask_consent(parent, PROVIDERS[pid], ph[2] if ph else ""):
            return False
        self.state.give_consent(pid, pidh, ph[2] if ph else "")
        return True


# ------------------------------------------------------------------ Engines tab
class ProviderBox(QGroupBox):
    def __init__(self, ctx: AvatarContext, pid: str, on_change: Callable):
        cls = PROVIDERS[pid]
        super().__init__(cls.title)
        self.ctx, self.pid, self.cls, self.on_change = ctx, pid, cls, on_change
        self.job = Job(self)
        self.open_url = lambda url: QDesktopServices.openUrl(QUrl(url))
        v = QVBoxLayout(self)
        self.status_lbl = label("")
        v.addWidget(self.status_lbl)
        v.addWidget(label("<br>".join(cls.capabilities.lines()), "muted"))
        notes = list(cls.capabilities.notes) + [f"Price: {cls.price}."]
        v.addWidget(label(" ".join(notes), "muted"))
        self.edits: Dict[str, QLineEdit] = {}
        for f in cls.fields:
            row = QHBoxLayout()
            row.addWidget(label(f.label), 1)
            e = QLineEdit()
            if f.secret:
                e.setEchoMode(QLineEdit.EchoMode.Password)
            e.setToolTip(f.hint)
            row.addWidget(e, 2)
            self.edits[f.name] = e
            v.addLayout(row)
        self.opts = QHBoxLayout()
        self._build_options()
        v.addLayout(self.opts)
        r = QHBoxLayout()
        self.save_btn = QPushButton("Save keys")
        self.save_btn.clicked.connect(self.save)
        self.test_btn = QPushButton("Test connection")
        self.test_btn.clicked.connect(self.test)
        self.act_btn = QPushButton("Activate engine")
        self.act_btn.setObjectName("primary")
        self.act_btn.clicked.connect(self.activate)
        self.forget_btn = QPushButton("Remove keys")
        self.forget_btn.clicked.connect(self.forget)
        get = QPushButton("Get a key")
        get.clicked.connect(lambda: self.open_url(cls.key_page))
        for b in (self.save_btn, self.test_btn, self.act_btn, self.forget_btn, get):
            r.addWidget(b)
        r.addStretch()
        v.addLayout(r)
        self.msg = label("", "muted")
        v.addWidget(self.msg)
        self.refresh()

    # per-provider options (only what each API really has)
    def _build_options(self):
        o = self.ctx.state.options(self.pid)
        if self.pid == "lemonslice":
            from ..avatars.lemonslice import MODELS
            self.model_box = QComboBox()
            for mid, name in MODELS:
                self.model_box.addItem(name, mid)
            self.model_box.setCurrentIndex(max(0, self.model_box.findData(o.get("model", ""))))
            self.model_box.currentIndexChanged.connect(
                lambda i: self.ctx.state.set_option(self.pid, "model", self.model_box.itemData(i)))
            self.zdr = QCheckBox("Zero Data Retention (only if LemonSlice turned it on for your account)")
            self.zdr.setChecked(bool(o.get("zdr_mode")))
            self.zdr.toggled.connect(lambda b: self.ctx.state.set_option(self.pid, "zdr_mode", bool(b)))
            self.opts.addWidget(label("Model:"))
            self.opts.addWidget(self.model_box)
            self.opts.addWidget(self.zdr)
        elif self.pid == "anam":
            from ..avatars.anam import MODELS
            self.model_box = QComboBox()
            for mid, name in MODELS:
                self.model_box.addItem(name, mid)
            self.model_box.setCurrentIndex(max(0, self.model_box.findData(o.get("avatar_model", ""))))
            self.model_box.currentIndexChanged.connect(
                lambda i: self.ctx.state.set_option(self.pid, "avatar_model", self.model_box.itemData(i)))
            self.voice_box = QComboBox()
            self.voice_box.addItem(o.get("voice_name") or ("Chosen voice" if o.get("voice_id") else
                                                          "Anam's first voice"), o.get("voice_id", ""))
            self.voice_box.currentIndexChanged.connect(self._voice_chosen)
            load = QPushButton("Load voices")
            load.clicked.connect(self.load_voices)
            self.opts.addWidget(label("Avatar model:"))
            self.opts.addWidget(self.model_box)
            self.opts.addWidget(label("Voice (for typed text):"))
            self.opts.addWidget(self.voice_box, 1)
            self.opts.addWidget(load)
        elif self.pid == "did":
            self.voice_edit = QLineEdit(o.get("voice_id", ""))
            self.voice_edit.setPlaceholderText("Microsoft voice id (blank = en-US-JennyMultilingualV2Neural)")
            self.voice_edit.editingFinished.connect(
                lambda: self.ctx.state.set_option(self.pid, "voice_id", self.voice_edit.text().strip()))
            self.opts.addWidget(label("Voice:"))
            self.opts.addWidget(self.voice_edit, 1)

    def _voice_chosen(self, i: int):
        self.ctx.state.set_option(self.pid, "voice_id", self.voice_box.itemData(i) or "")
        self.ctx.state.set_option(self.pid, "voice_name", self.voice_box.itemText(i))

    def load_voices(self):
        if status_of(self.pid, self.ctx.creds, self.ctx.state) not in (CONFIGURED, ERROR):
            self.msg.setText(_c("Save your Anam key first.", WARN))
            return
        self.msg.setText("Loading Anam's voices...")

        def work():
            from ..avatars.runner import AvatarRunner
            r = AvatarRunner(self.pid, self.ctx.creds.get(self.pid), self.ctx.state, play_audio=False)
            try:
                return r._run(r.provider.voices(), 30)
            finally:
                r.close()

        def done(voices, err):
            if err:
                self.msg.setText(_c(err, WARN))
                return
            cur = self.ctx.state.options(self.pid).get("voice_id", "")
            self.voice_box.blockSignals(True)
            self.voice_box.clear()
            for vid, name in voices:
                self.voice_box.addItem(name, vid)
            self.voice_box.setCurrentIndex(max(0, self.voice_box.findData(cur)))
            self.voice_box.blockSignals(False)
            self._voice_chosen(self.voice_box.currentIndex())
            self.msg.setText(f"{len(voices)} voices loaded.")
        self.job.run(work, done)

    def refresh(self):
        st = self.ctx.status(self.pid)
        active = self.ctx.state.active == self.pid
        t = self.ctx.state.test_result(self.pid)
        extra = ""
        if t:
            extra = " - " + t.get("message", "")
        self.status_lbl.setText(_c(f"<b>{st}</b>", STATUS_COLOR.get(st, MUTED)) +
                                (_c("  (active engine)", GOOD) if active else "") + _c(extra, MUTED))
        saved = self.ctx.creds.get(self.pid)
        for f in self.cls.fields:
            e = self.edits[f.name]
            v = saved.get(f.name, "")
            if f.secret:
                e.setPlaceholderText(masked(v) or f.hint)
            else:
                e.setPlaceholderText(v or f.hint)
        self.act_btn.setEnabled(self.ctx.ready(self.pid) and not active)
        self.test_btn.setEnabled(bool(saved) and not self.job.busy)

    def save(self):
        vals = {n: e.text() for n, e in self.edits.items()}
        if not any(v.strip() for v in vals.values()):
            self.msg.setText(_c("Type a key first.", WARN))
            return
        try:
            self.ctx.creds.save(self.pid, vals)
        except ValueError as e:
            self.msg.setText(_c(str(e), WARN))
            return
        for e in self.edits.values():
            e.clear()
        self.ctx.state.clear_test(self.pid)          # a new key must pass its own test
        if self.ctx.state.active == self.pid:
            self.ctx.state.set_active(None)
        missing = self.cls.missing(self.ctx.creds.get(self.pid))
        self.msg.setText(_c("Saved (encrypted on this computer). Still needed: " + ", ".join(missing), WARN)
                         if missing else _c("Saved (encrypted on this computer). Press Test connection.", GOOD))
        self.refresh()
        self.on_change()

    def test(self):
        self.msg.setText(f"Testing {self.cls.title}...")
        self.test_btn.setEnabled(False)

        def work():
            from ..avatars.runner import AvatarRunner
            r = AvatarRunner(self.pid, self.ctx.creds.get(self.pid), self.ctx.state, play_audio=False)
            try:
                return r.check()
            finally:
                r.close()

        def done(msg, err):
            self.ctx.state.save_test(self.pid, err is None, msg or err)
            self.msg.setText(_c(msg, GOOD) if err is None else _c(err, BAD))
            self.refresh()
            self.on_change()
        self.job.run(work, done)

    def activate(self):
        if not self.ctx.ready(self.pid):
            self.msg.setText(_c("Test the connection first. Only a passed test can be activated.", WARN))
            return
        self.ctx.state.set_active(self.pid)
        self.msg.setText(_c(f"{self.cls.title} is the active avatar engine in the workspace.", GOOD))
        self.on_change()

    def forget(self):
        self.ctx.creds.forget(self.pid)
        self.ctx.state.clear_test(self.pid)
        if self.ctx.state.active == self.pid:
            self.ctx.state.set_active(None)
        self.msg.setText("Keys removed from this computer.")
        self.refresh()
        self.on_change()


class BuiltinBox(QGroupBox):
    def __init__(self, ctx: AvatarContext, key: str, title: str, mode: str, text: str, on_change, open_upgrades):
        super().__init__(title)
        self.ctx, self.mode, self.on_change = ctx, mode, on_change
        v = QVBoxLayout(self)
        self.status_lbl = label("")
        v.addWidget(self.status_lbl)
        v.addWidget(label(text, "muted"))
        r = QHBoxLayout()
        up = QPushButton("Open Upgrades")
        up.clicked.connect(open_upgrades)
        self.act_btn = QPushButton("Use in Live Session")
        self.act_btn.clicked.connect(self.activate)
        r.addWidget(up)
        r.addWidget(self.act_btn)
        r.addStretch()
        v.addLayout(r)
        self.refresh()

    def _usable(self) -> bool:
        u = upgrades.usable_engines(self.ctx.st.settings)
        return ("full_look" in u) if self.mode == "full" else bool({"cloud_swap", "local_swap"} & set(u))

    def refresh(self):
        ok = self._usable()
        in_use = ok and self.ctx.st.chosen_engine() is not None and \
            (self.ctx.st.settings.look_mode == self.mode or (self.mode == "swap" and
                                                            self.ctx.st.chosen_engine() != "full_look"))
        self.status_lbl.setText(_c("<b>Configured</b>", GOOD) + (_c("  (used in Live Session)", GOOD) if in_use else "")
                                if ok else _c("<b>Not configured</b> - set it up on the Upgrades page.", MUTED))
        self.act_btn.setEnabled(ok and not in_use)

    def activate(self):
        if not self._usable():
            return
        self.ctx.st.settings.look_mode = self.mode
        self.ctx.st.settings.save()
        self.on_change()


class EnginesTab(QWidget):
    def __init__(self, ctx: AvatarContext, on_change, open_upgrades):
        super().__init__()
        from .pages import page_frame
        frame, lay = page_frame("AI Avatar Engines", "Pick the engine that makes your digital human. "
                                "MirrorCall's own looks follow your webcam; the avatar engines make a live, "
                                "talking person from one photo, driven by your voice or typed text.")
        self.builtins = [BuiltinBox(ctx, *b, on_change, open_upgrades) for b in BUILTIN]
        for b in self.builtins:
            lay.addWidget(b)
        lay.addWidget(label("External avatar engines - each needs its own account and key. Keys are encrypted "
                            "on this computer and never shared.", "muted"))
        self.boxes = {pid: ProviderBox(ctx, pid, on_change) for pid in PROVIDERS}
        for b in self.boxes.values():
            lay.addWidget(b)
        lay.addStretch()
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.addWidget(frame)

    def refresh(self):
        for b in self.builtins:
            b.refresh()
        for b in self.boxes.values():
            b.refresh()


# ------------------------------------------------------------------ Workspace tab
class WorkspaceTab(QWidget):
    def __init__(self, ctx: AvatarContext, on_change):
        super().__init__()
        from .pages import page_frame
        self.ctx, self.on_change = ctx, on_change
        self.job = Job(self)
        self.stop_job = Job(self)
        self._prepared: Optional[str] = None          # "<provider>:<photo id>" once the avatar is made
        frame, lay = page_frame("Avatar workspace", "1. Photo  2. Engine  3. Make the avatar  4. Start  "
                                "5. Type or talk  6. Watch  7. Stop")
        top = QHBoxLayout()
        g1 = QGroupBox("Photo")
        l1 = QVBoxLayout(g1)
        self.photo_view = VideoView("No photo", 180, 180)
        self.photo_view.setMaximumWidth(240)
        l1.addWidget(self.photo_view)
        self.photo_lbl = label("", "muted")
        l1.addWidget(self.photo_lbl)
        b1 = QPushButton("Use my Twin Studio face")
        b1.clicked.connect(self.use_profile)
        b2 = QPushButton("Choose photo...")
        b2.clicked.connect(self.choose_photo)
        l1.addWidget(b1)
        l1.addWidget(b2)
        top.addWidget(g1)

        g2 = QGroupBox("Engine and session")
        l2 = QVBoxLayout(g2)
        self.engine_box = QComboBox()
        self.engine_box.setPlaceholderText("No avatar engine set up yet")
        self.engine_box.currentIndexChanged.connect(self.engine_changed)
        l2.addWidget(label("Engine"))
        l2.addWidget(self.engine_box)
        self.mode_box = QComboBox()
        from ..avatars.anam import MODES
        for m, name in MODES:
            self.mode_box.addItem(name, m)
        self.mode_box.currentIndexChanged.connect(self.mode_changed)
        l2.addWidget(self.mode_box)
        r = QHBoxLayout()
        self.prep_btn = QPushButton("Make avatar")
        self.prep_btn.clicked.connect(self.prepare)
        self.start_btn = QPushButton("Start session")
        self.start_btn.setObjectName("primary")
        self.start_btn.clicked.connect(self.start)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setObjectName("danger")
        self.stop_btn.clicked.connect(self.stop)
        for b in (self.prep_btn, self.start_btn, self.stop_btn):
            r.addWidget(b)
        l2.addLayout(r)
        self.delete_btn = QPushButton("Delete this photo's avatar from the provider")
        self.delete_btn.clicked.connect(self.delete_remote)
        l2.addWidget(self.delete_btn)
        self.info = label("", "muted")
        l2.addWidget(self.info)
        l2.addStretch()
        top.addWidget(g2, 1)
        lay.addLayout(top)

        self.view = VideoView("The live avatar appears here", 480, 420)
        lay.addWidget(self.view)
        r2 = QHBoxLayout()
        self.text = QLineEdit()
        self.text.setPlaceholderText("Type what the avatar should say, then press Say")
        self.text.returnPressed.connect(self.say)
        self.say_btn = QPushButton("Say")
        self.say_btn.clicked.connect(self.say)
        self.mic_btn = QPushButton("Microphone: off")
        self.mic_btn.setCheckable(True)
        self.mic_btn.toggled.connect(self.mic_toggled)
        self.int_btn = QPushButton("Stop talking")
        self.int_btn.clicked.connect(self.interrupt)
        self.mute = QCheckBox("Mute avatar voice")
        self.mute.toggled.connect(self._mute)
        r2.addWidget(self.text, 1)
        for w in (self.say_btn, self.mic_btn, self.int_btn, self.mute):
            r2.addWidget(w)
        lay.addLayout(r2)
        self.stats_lbl = label("", "muted")
        lay.addWidget(self.stats_lbl)
        self.err_lbl = label("")
        lay.addWidget(self.err_lbl)
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.addWidget(frame)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.refresh()

    # ----- photo -----
    def use_profile(self):
        self.ctx.photo = None
        self._prepared = None
        self.refresh()

    def choose_photo(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose a photo", "", "Images (*.jpg *.jpeg *.png *.webp)")
        if path:
            self.load_photo_file(path)

    def load_photo_file(self, path: str) -> Optional[str]:
        from pathlib import Path
        from .. import tracking
        try:
            rgb = aphoto.decode(Path(path).read_bytes())
        except (OSError, ProviderError) as e:
            self.info.setText(_c(f"Could not open the photo: {e}", WARN))
            return "error"
        lm = tracking.detect_once(rgb)
        if lm is None:
            self.info.setText(_c("No face found in this photo. Use a clear, front-facing photo.", WARN))
            return "no face"
        self.ctx.photo = (rgb, lm, "", f"Photo file: {Path(path).name}")
        self._prepared = None
        self.refresh()
        return None

    # ----- engine -----
    def refresh(self):
        ph = self.ctx.current_photo()
        if ph is None:
            self.photo_view.clear_frame()
            self.photo_lbl.setText("Choose a photo, or add a face in Twin Studio.")
        else:
            self.photo_view.show_frame(ph[0])
            self.photo_lbl.setText(ph[3])
        cur = self.engine_box.currentData() or self.ctx.state.active
        self.engine_box.blockSignals(True)
        self.engine_box.clear()
        for pid, cls in PROVIDERS.items():
            st = self.ctx.status(pid)
            ready = self.ctx.ready(pid)
            self.engine_box.addItem(f"{cls.title} - {st if ready or st != CONFIGURED else 'not tested yet'}", pid)
            item = self.engine_box.model().item(self.engine_box.count() - 1)
            if not ready:
                item.setEnabled(False)                 # never pick an engine that is not set up and tested
        i = self.engine_box.findData(cur)
        if i < 0 or not self.ctx.ready(cur or ""):
            i = next((k for k in range(self.engine_box.count()) if self.ctx.ready(self.engine_box.itemData(k))), -1)
        self.engine_box.setCurrentIndex(i)
        self.engine_box.blockSignals(False)
        self._update_controls()

    def pid(self) -> Optional[str]:
        p = self.engine_box.currentData()
        return p if p and self.ctx.ready(p) else None

    def _update_controls(self):
        pid = self.pid()
        r = self.ctx.runner
        live = r is not None and r.live
        caps = PROVIDERS[pid].capabilities if pid else None
        self.mode_box.setVisible(pid == "anam")
        if pid == "anam":
            m = self.ctx.state.options("anam").get("mode", "text")
            self.mode_box.blockSignals(True)
            self.mode_box.setCurrentIndex(max(0, self.mode_box.findData(m)))
            self.mode_box.blockSignals(False)
        busy = self.job.busy
        ph = self.ctx.current_photo() is not None
        self.prep_btn.setEnabled(bool(pid) and ph and not live and not busy)
        self.start_btn.setEnabled(bool(pid) and ph and not live and not busy)
        self.stop_btn.setEnabled(live and not busy)
        self.delete_btn.setEnabled(bool(pid) and ph and not live and not busy)
        anam_mode = self.ctx.state.options("anam").get("mode", "text") if pid == "anam" else None
        can_text = bool(caps and caps.text_input and anam_mode != "voice")
        can_voice = bool(caps and caps.voice_input and anam_mode != "text")
        self.text.setEnabled(live and can_text)
        self.say_btn.setEnabled(live and can_text)
        self.mic_btn.setEnabled(live and can_voice)
        self.int_btn.setEnabled(live)
        if not pid:
            self.info.setText("No avatar engine is set up yet. Add a key and pass Test connection on the "
                              "Engines tab.")
        elif not self.job.busy and not live:
            how = []
            if can_text:
                how.append("type text")
            if can_voice:
                how.append("talk into your microphone")
            self.info.setText(f"{PROVIDERS[pid].title}: you can " + " or ".join(how) + ".")

    def engine_changed(self, i: int):
        self._prepared = None
        if self.ctx.runner is not None:                 # switching engines without restarting MirrorCall
            self.stop(then=self.refresh)
        else:
            self._update_controls()

    def mode_changed(self, i: int):
        self.ctx.state.set_option("anam", "mode", self.mode_box.itemData(i))
        if self.ctx.runner is not None and self.ctx.runner.live:     # a new mode needs a new session
            self.stop()
        self._update_controls()

    # ----- the steps -----
    def _jpeg(self, pid: str) -> Optional[bytes]:
        ph = self.ctx.current_photo()
        if ph is None:
            return None
        return aphoto.for_provider(pid, ph[0], ph[1])

    def _runner(self, pid: str):
        r = self.ctx.runner
        if r is None or r.pid != pid or not r.live:          # fresh keys and options for a new session
            if r is not None:
                r.close()
            r = self.ctx.make_runner(pid)
            self.ctx.runner = r
        if r.speaker is not None:
            r.speaker.muted = self.mute.isChecked()
        return r

    def prepare(self, then: Optional[Callable] = None):
        pid = self.pid()
        if not pid:
            return
        try:
            jpeg = self._jpeg(pid)
        except ProviderError as e:
            self.err_lbl.setText(_c(str(e), BAD))
            return
        if jpeg is None or not self.ctx.consent(self, pid, jpeg):
            self.info.setText(_c("The photo was not sent.", WARN))
            return
        self.info.setText(f"Making the avatar with {PROVIDERS[pid].title}...")
        self.err_lbl.setText("")
        r = self._runner(pid)

        def done(msg, err):
            if err:
                self.err_lbl.setText(_c(err, BAD))
            else:
                self._prepared = f"{pid}:{photo_id(jpeg)}"
                self.info.setText(_c(msg, GOOD))
                if then:
                    then()
            self._update_controls()
        self.job.run(lambda: r.prepare(jpeg), done)
        self._update_controls()

    def start(self):
        pid = self.pid()
        if not pid:
            return
        try:
            jpeg = self._jpeg(pid)
        except ProviderError as e:
            self.err_lbl.setText(_c(str(e), BAD))
            return
        if jpeg is None:
            return
        if self._prepared != f"{pid}:{photo_id(jpeg)}":
            self.prepare(then=self.start)                 # make the avatar first, then start
            return
        r = self.ctx.runner if (self.ctx.runner and self.ctx.runner.pid == pid) else self._runner(pid)
        self.info.setText(f"Connecting to {PROVIDERS[pid].title}...")

        def done(_, err):
            if err:
                self.err_lbl.setText(_c(err, BAD))
            else:
                self.timer.start(40)
            self._update_controls()
            self.on_change()
        self.job.run(r.start, done)
        self._update_controls()

    def stop(self, then: Optional[Callable] = None):
        r = self.ctx.runner
        self.mic_btn.blockSignals(True)
        self.mic_btn.setChecked(False)
        self.mic_btn.setText("Microphone: off")
        self.mic_btn.blockSignals(False)
        if r is None:
            return

        def done(_, err):
            self.timer.stop()
            self.view.clear_frame()
            self.ctx.runner = None
            self._prepared = None if then else self._prepared
            self._update_controls()
            self.on_change()
            if then:
                then()
        self.stop_job.run(r.close, done)

    def say(self):
        r = self.ctx.runner
        t = self.text.text().strip()
        if r is None or not t:
            return
        self.text.clear()
        self._side(lambda: r.say(t))

    def interrupt(self):
        r = self.ctx.runner
        if r is not None:
            self._side(r.interrupt)

    def mic_toggled(self, on: bool):
        r = self.ctx.runner
        if r is None:
            return
        if on:
            err = r.mic_on()
            if err:
                self.err_lbl.setText(_c(err, BAD))
                self.mic_btn.blockSignals(True)
                self.mic_btn.setChecked(False)
                self.mic_btn.blockSignals(False)
                return
            self.mic_btn.setText("Microphone: on")
        else:
            r.mic_off()
            self.mic_btn.setText("Microphone: off")

    def _mute(self, on: bool):
        r = self.ctx.runner
        if r is not None and r.speaker is not None:
            r.speaker.muted = on

    def _side(self, fn):
        def work():
            try:
                fn()
            except ProviderError as e:
                self.ctx.runner and self.ctx.runner.stats.errors.append(str(e))
        threading.Thread(target=work, daemon=True).start()

    def delete_remote(self):
        pid = self.pid()
        jpeg = self._jpeg(pid) if pid else None
        if not jpeg:
            return
        pidh = photo_id(jpeg)
        r = self._runner(pid)

        def done(msg, err):
            if not err:
                self.ctx.state.withdraw_consent(pid, pidh)
                self._prepared = None
            self.info.setText(_c(err, BAD) if err else _c(msg + " Consent for this photo was withdrawn.", GOOD))
            self._update_controls()
        self.job.run(lambda: r.remove_remote(pidh), done)

    # ----- live view -----
    def _tick(self):
        r = self.ctx.runner
        if r is None:
            self.timer.stop()
            return
        if r.latest is not None:
            self.view.show_frame(r.latest)
        s = r.stats
        audio = "muted" if self.mute.isChecked() else ("playing" if r.speaker and r.speaker._rate else "waiting")
        if r.mic is not None:
            audio += ", microphone on" + (" (hearing you)" if r.gate.talking else "")
        parts = [f"Engine: {r.cls.title}", f"Status: {r.status}" + (" (stalled)" if r.stalled else ""),
                 "First picture: " + (f"{s.first_frame_s:.1f} s" if s.first_frame_s is not None else "-"),
                 f"Pictures/s: {s.fps:.0f}" if s.fps else "Pictures/s: -",
                 f"Size: {s.width} x {s.height}" if s.width else "Size: -",
                 "Reply delay: " + (f"{s.reply_delay_s:.1f} s" if s.reply_delay_s is not None else "-"),
                 f"Audio: {audio}"]
        self.stats_lbl.setText("   |   ".join(parts) + "<br>" + _c("All numbers measured on this computer.", MUTED))
        if s.errors:
            self.err_lbl.setText(_c(s.errors[-1], BAD))
        if not r.live and r.status == ERROR:
            self.timer.stop()
            self._update_controls()

    def shutdown(self):
        r, self.ctx.runner = self.ctx.runner, None
        if r is not None:
            r.close()


# ------------------------------------------------------------------ Tests tab
class TestsTab(QWidget):
    def __init__(self, ctx: AvatarContext):
        super().__init__()
        from .pages import page_frame
        self.ctx = ctx
        self.job = Job(self)
        self._progress = ""
        frame, lay = page_frame("Provider tests", "Run the same photo on each set-up provider and compare. "
                                "Each test opens a real, paid session for about 20 seconds, then stops it.")
        g = QGroupBox("Run")
        gl = QVBoxLayout(g)
        self.checks: Dict[str, QCheckBox] = {}
        row = QHBoxLayout()
        for pid, cls in PROVIDERS.items():
            c = QCheckBox(cls.title)
            self.checks[pid] = c
            row.addWidget(c)
        row.addStretch()
        gl.addLayout(row)
        r2 = QHBoxLayout()
        r2.addWidget(label("Seconds per provider:"))
        self.secs = QSpinBox()
        self.secs.setRange(8, 120)
        self.secs.setValue(20)
        r2.addWidget(self.secs)
        self.run_btn = QPushButton("Run tests with the workspace photo")
        self.run_btn.setObjectName("primary")
        self.run_btn.clicked.connect(self.run)
        r2.addWidget(self.run_btn)
        r2.addStretch()
        gl.addLayout(r2)
        self.prog = label("", "muted")
        gl.addWidget(self.prog)
        lay.addWidget(g)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Provider", "When", "Measured on this computer",
                                              "Provider-reported", "Your ratings (1-5)", "Errors / notes"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setWordWrap(True)
        self.table.setMinimumHeight(260)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        for col in (0, 1):
            hh.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        self.table.verticalHeader().setVisible(False)
        lay.addWidget(self.table)
        rr = QHBoxLayout()
        rr.addWidget(QLabel("Rate the selected test:"))
        self.rates: Dict[str, QSpinBox] = {}
        for name in atest.RATINGS:
            rr.addWidget(label(name))
            s = QSpinBox()
            s.setRange(0, 5)
            s.setSpecialValueText("-")
            self.rates[name] = s
            rr.addWidget(s)
        sv = QPushButton("Save ratings")
        sv.clicked.connect(self.save_ratings)
        rr.addWidget(sv)
        rr.addStretch()
        lay.addLayout(rr)
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.addWidget(frame)
        self.timer = QTimer(self)
        self.timer.timeout.connect(lambda: self.prog.setText(self._progress))
        self.refresh()

    def refresh(self):
        for pid, c in self.checks.items():
            ok = self.ctx.ready(pid)
            c.setEnabled(ok)
            if not ok:
                c.setChecked(False)
            c.setToolTip("" if ok else "Add a key and pass Test connection first.")
        rows = atest.load_results()
        self.table.setRowCount(len(rows))
        for i, row in enumerate(rows):
            vals = [row.get("title", row.get("provider", "")),
                    time.strftime("%Y-%m-%d %H:%M", time.localtime(row.get("when", 0))),
                    "\n".join(atest.describe(row)),
                    "\n".join(f"{k}: {v}" for k, v in (row.get("provider_reported") or {}).items()) or
                    "Nothing reported",
                    "\n".join(f"{k}: {v}" for k, v in (row.get("ratings") or {}).items()) or "Not rated",
                    "\n".join((row.get("errors") or []) + (row.get("notes") or [])) or "-"]
            for j, t in enumerate(vals):
                self.table.setItem(i, j, QTableWidgetItem(t))
        self.table.resizeRowsToContents()

    def run(self):
        chosen = [p for p, c in self.checks.items() if c.isChecked() and self.ctx.ready(p)]
        ph = self.ctx.current_photo()
        if not chosen:
            self.prog.setText(_c("Tick at least one set-up provider.", WARN))
            return
        if ph is None:
            self.prog.setText(_c("Choose a photo in the workspace first.", WARN))
            return
        if self.ctx.runner is not None and self.ctx.runner.live:
            self.prog.setText(_c("Stop the workspace session first.", WARN))
            return
        jobs = []
        for pid in chosen:                                   # consent for each provider, before anything is sent
            jpeg = aphoto.for_provider(pid, ph[0], ph[1])
            if not self.ctx.consent(self, pid, jpeg):
                self.prog.setText(_c(f"Not sent to {PROVIDERS[pid].title}: no consent.", WARN))
                continue
            jobs.append((pid, jpeg))
        if not jobs:
            return
        secs = self.secs.value()
        self.run_btn.setEnabled(False)
        self.timer.start(300)

        def work():
            voice = None
            if any(PROVIDERS[p].capabilities.voice_input for p, _ in jobs):
                voice = atest.speech_sample()
            for pid, jpeg in jobs:
                self._progress = f"{PROVIDERS[pid].title}: starting..."
                r = self.ctx.make_runner(pid)
                try:
                    res = atest.run_test(r, jpeg, secs, voice=voice,
                                         progress=lambda s, t=PROVIDERS[pid].title: setattr(self, "_progress",
                                                                                            f"{t}: {s}"))
                finally:
                    r.close()
                atest.save_result(res)
            return len(jobs)

        def done(n, err):
            self.timer.stop()
            self.run_btn.setEnabled(True)
            self.prog.setText(_c(err, BAD) if err else _c(f"Finished {n} test(s). Rate each one below.", GOOD))
            self.refresh()
        self.job.run(work, done)

    def save_ratings(self):
        i = self.table.currentRow()
        if i < 0:
            return
        atest.set_ratings(i, {k: s.value() for k, s in self.rates.items() if s.value() > 0})
        self.refresh()


# ------------------------------------------------------------------ the page
class AvatarEnginesPage(QWidget):
    def __init__(self, st: AppState, on_change, open_upgrades: Callable = lambda: None):
        super().__init__()
        self.ctx = AvatarContext(st)
        self._outer_change = on_change
        self.tabs = QTabWidget()
        self.engines = EnginesTab(self.ctx, self._changed, open_upgrades)
        self.workspace = WorkspaceTab(self.ctx, self._changed)
        self.tests = TestsTab(self.ctx)
        self.tabs.addTab(self.engines, "Engines")
        self.tabs.addTab(self.workspace, "Workspace")
        self.tabs.addTab(self.tests, "Provider tests")
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.addWidget(self.tabs)

    def _changed(self):
        self.refresh()

    def refresh(self):
        self.engines.refresh()
        self.workspace._update_controls() if self.ctx.runner is not None else self.workspace.refresh()
        self.tests.refresh()

    def shutdown(self):
        self.workspace.shutdown()
