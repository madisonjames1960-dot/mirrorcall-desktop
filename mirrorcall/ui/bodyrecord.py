"""Record a full body video with the webcam, step by step (made for first-time users).

The window shows the camera, says exactly what to do, counts down 3-2-1, records, checks the video
(face visible, hand clearly raised...) and saves it encrypted with the twin. Nothing is uploaded.
"""
from __future__ import annotations

import threading
import time
from typing import Callable, List, Optional

import cv2
import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from ..body import clips as C
from .widgets import VideoView, label

STEPS = {
    "idle": ("Sitting video (needed)", 15,
             "Sit exactly as you will in your calls: same chair, same clothes, same light.<br>"
             "• Your head, shoulders and hands must all be in the picture (sit back a little).<br>"
             "• Look at the camera, relax, breathe normally. Small natural moves are good.<br>"
             "• Keep your hands resting on the desk or your lap. <b>Don't talk</b> - your live face does that."),
    "hand": ("Raise-hand video (optional)", 7,
             "Start with your hands down, looking at the camera.<br>"
             "• When it says <b>GO</b>: slowly raise one hand above your shoulder (like asking a question),<br>"
             "• hold it up for 2 seconds, then slowly lower it back down.<br>"
             "• Keep your head still and facing the camera."),
    "wave": ("Wave video (optional)", 7,
             "Start with your hands down, looking at the camera.<br>"
             "• When it says <b>GO</b>: raise one hand and wave (side to side) for 2-3 seconds,<br>"
             "• then lower it back down.<br>"
             "• Keep your head still and facing the camera."),
}
COUNTDOWN_S = 3


class CameraFeed:
    """Reads the webcam in the background; keeps the latest picture and, while recording, all of them."""

    def __init__(self, source):
        self.src = source
        self.latest: Optional[np.ndarray] = None
        self.error: Optional[str] = None
        self.recording = False
        self.frames: List[np.ndarray] = []
        self.times: List[float] = []
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self):
        if self.src is None:
            self.error = "Camera not found or in use by another app. Close other camera apps and try again."
            return
        bad = 0
        while not self._stop.is_set():
            ok, bgr = self.src.read()
            if not ok or bgr is None:
                bad += 1
                if bad > 60:
                    self.error = "The camera stopped sending pictures."
                    return
                time.sleep(0.03)
                continue
            bad = 0
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            self.latest = rgb
            if self.recording:
                self.frames.append(rgb)
                self.times.append(time.perf_counter())
            time.sleep(0.001)

    def stop(self):
        self._stop.set()
        self._t.join(2)
        try:
            self.src.release()
        except Exception:
            pass


class BodyRecordDialog(QDialog):
    def __init__(self, kind: str, camera_factory: Callable, on_saved: Callable[[C.BodyClip], None], parent=None,
                 clock: Callable[[], float] = time.perf_counter):
        super().__init__(parent)
        self.kind = kind
        self.on_saved = on_saved
        self.clock = clock
        title, self.seconds, how = STEPS[kind]
        self.setWindowTitle(f"MirrorCall - {title}")
        self.resize(760, 640)
        lay = QVBoxLayout(self)
        lay.addWidget(label(f"<b>{title}</b> - {self.seconds} seconds"))
        lay.addWidget(label(how))
        self.view = VideoView("Starting camera...", 640, 400)
        lay.addWidget(self.view, 1)
        self.msg = QLabel("When you are ready, click Start. A 3-2-1 countdown gives you time to get in position.")
        self.msg.setWordWrap(True)
        lay.addWidget(self.msg)
        row = QHBoxLayout()
        self.start_btn = QPushButton("Start")
        self.start_btn.setObjectName("primary")
        self.start_btn.clicked.connect(self.start)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.reject)
        row.addWidget(self.start_btn)
        row.addStretch()
        row.addWidget(self.cancel_btn)
        lay.addLayout(row)
        self.state = "ready"            # ready -> countdown -> recording -> checking -> done/problem
        self.result: Optional[C.BodyClip] = None
        self.problem: Optional[str] = None
        self._progress = 0.0
        self.feed = CameraFeed(camera_factory())
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(40)

    # ----- steps -----
    def start(self):
        if self.feed.error:
            return
        self.result = self.problem = None
        self.state, self._t0 = "countdown", self.clock()
        self.start_btn.setEnabled(False)

    def tick(self):
        f = self.feed
        if f.error:
            self.msg.setText(f"<span style='color:#FF7B7B'>{f.error}</span>")
            self.start_btn.setEnabled(False)
            return
        if f.latest is not None:
            view = cv2.flip(f.latest, 1).copy()               # mirror: feels natural
            self._overlay(view)
            self.view.show_frame(view)
        now = self.clock()
        if self.state == "countdown":
            left = COUNTDOWN_S - (now - self._t0)
            if left <= 0:
                f.frames, f.times = [], []
                f.recording = True
                self.state, self._t0 = "recording", now
            else:
                self.msg.setText(f"Get ready... {int(left) + 1}")
        elif self.state == "recording":
            left = self.seconds - (now - self._t0)
            self.msg.setText(("GO! " if self.kind != "idle" else "Recording - relax and breathe... ")
                             + f"{max(0, int(left) + 1)} s")
            if left <= 0:
                f.recording = False
                self.state = "checking"
                self.msg.setText("Checking your video...")
                threading.Thread(target=self._check, daemon=True).start()
        elif self.state == "checking":
            self.msg.setText(f"Checking your video... {int(self._progress * 100)}%")
        elif self.state == "problem":
            self.msg.setText(f"<span style='color:#FFC66D'>{self.problem}</span><br>Click <b>Try again</b>.")
            self.start_btn.setText("Try again")
            self.start_btn.setEnabled(True)
            self.state = "ready"
        elif self.state == "done":
            tip = ""
            if self.result is not None and self.result.extra.get("head_moves", 0) > 0.25:
                tip = ("<br><span style='color:#FFC66D'>Tip: your head moved quite a lot. It works, but for the "
                       "best result record again keeping your head still and facing the camera.</span>")
            self.msg.setText("<span style='color:#6EE7A8'>Saved! You can close this window.</span>" + tip)
            self.start_btn.setEnabled(False)
            self.cancel_btn.setText("Close")
            self.state = "closed"

    def _check(self):
        f = self.feed
        frames, times = list(f.frames), list(f.times)
        fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 2 and times[-1] > times[0] else 20.0
        try:
            clip = C.prepare(self.kind, frames, fps, progress=lambda p: setattr(self, "_progress", p))
            self.on_saved(clip)
            self.result = clip
            self.state = "done"
        except C.ClipProblem as e:
            self.problem = str(e)
            self.state = "problem"
        except Exception as e:                                    # never crash the app
            self.problem = f"Something went wrong while checking the video: {e}"
            self.state = "problem"

    def _overlay(self, img: np.ndarray) -> None:
        """Simple framing guide: the head should be in the upper middle, hands visible below."""
        h, w = img.shape[:2]
        color = (110, 231, 168) if self.state != "recording" else (255, 90, 90)
        cv2.rectangle(img, (int(w * 0.33), int(h * 0.08)), (int(w * 0.67), int(h * 0.5)), color, 2)
        cv2.putText(img, "head here", (int(w * 0.35), int(h * 0.08) + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1,
                    cv2.LINE_AA)
        if self.state == "recording":
            cv2.circle(img, (30, 30), 12, (255, 60, 60), -1)

    def done(self, r):                                           # closing the window always frees the camera
        self.timer.stop()
        self.feed.stop()
        super().done(r)
