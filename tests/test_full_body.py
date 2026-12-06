"""Full body: body videos + live face. Uses the sample photo (it shows head, shoulders and body)
made into short videos. Real-person hand gestures need a real webcam: see docs/TESTING_STATUS.md."""
import math
import time

import cv2
import numpy as np
import pytest

from mirrorcall import tracking
from mirrorcall.benchmark import sample_face
from mirrorcall.body import clips as C
from mirrorcall.body.player import BodyPlayer
from mirrorcall.body.pose import L_SHOULDER, L_WRIST, R_SHOULDER, R_WRIST, GestureDetector
from mirrorcall.engines import EngineParams
from mirrorcall.engines.full_body import FullBodyEngine
from mirrorcall.engines.lite_warp import LiteWarpEngine

from test_engine import _open_jaw


def _sway(img, n, amp=3.0, tint=None):
    h, w = img.shape[:2]
    out = []
    for i in range(n):
        m = cv2.getRotationMatrix2D((w / 2, h * 0.9), amp * math.sin(i / 7), 1.0)
        f = cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
        if tint is not None:
            f = np.clip(f.astype(int) + tint, 0, 255).astype(np.uint8)
        out.append(f)
    return out


@pytest.fixture(scope="module")
def idle_clip():
    return C.prepare("idle", _sway(sample_face(), 120), 20.0)


class FakePose:
    """Gesture clips: wrist height per frame (0 = down .. 1 = high). Real webcams: see TESTING_STATUS."""
    def __init__(self, heights):
        self.h = list(heights)
        self.i = 0

    def process(self, rgb):
        y = 0.9 - 0.7 * self.h[min(self.i, len(self.h) - 1)]
        self.i += 1
        p = np.zeros((33, 4), np.float32)
        p[:, 3] = 1.0
        p[L_SHOULDER, :2] = (0.6, 0.5)
        p[R_SHOULDER, :2] = (0.2, 0.5)
        p[L_WRIST, :2] = (0.65, y)
        p[R_WRIST, :2] = (0.25, 0.95)
        return p

    def close(self):
        pass


@pytest.fixture(scope="module")
def hand_clip():
    import mirrorcall.body.pose as P
    heights = [0] * 10 + [i / 10 for i in range(11)] + [1] * 10 + [1 - i / 10 for i in range(11)] + [0] * 8
    orig = P.PoseTracker
    P.PoseTracker = lambda: FakePose(heights)
    try:
        return C.prepare("hand", _sway(sample_face(), len(heights), tint=(10, 0, 0)), 20.0)
    finally:
        P.PoseTracker = orig


# ---------------- clips ----------------
def test_idle_clip_is_prepared_and_stored_small(idle_clip):
    assert len(idle_clip) == 120 and idle_clip.fps == 20.0
    assert idle_clip.face_lm.shape == (120, 478, 3)
    raw = sum(f.nbytes for f in _sway(sample_face(), 120))
    assert sum(len(j) for j in idle_clip.jpegs) < raw / 5          # kept as JPEG, not raw pictures
    again = C.BodyClip.from_bytes(idle_clip.to_bytes())
    assert len(again) == 120 and np.allclose(again.face_lm, idle_clip.face_lm, atol=0.5)
    assert again.frame(5).shape == sample_face().shape


def test_clip_problems_are_explained():
    img = sample_face()
    with pytest.raises(C.ClipProblem, match="too short"):
        C.prepare("idle", _sway(img, 40), 20.0)                  # 2 s
    blank = [np.full_like(img, 50) for _ in range(120)]
    with pytest.raises(C.ClipProblem, match="face was not visible"):
        C.prepare("idle", blank, 20.0)


def test_gesture_clip_finds_its_highest_point(hand_clip):
    assert 18 <= hand_clip.peak <= 32, hand_clip.peak


def test_body_clips_saved_encrypted(tmp_path, idle_clip):
    from mirrorcall.profiles import ConsentRecord, ProfileManager
    from mirrorcall.secure_store import SecureStore
    pm = ProfileManager(SecureStore(), tmp_path)
    img = sample_face()
    pid = pm.create("Me", img, tracking.detect_once(img), ConsentRecord("Me", "I agree", time.time(), True, "test"))
    pm.save_body_clip(pid, idle_clip)
    f = next(tmp_path.glob(f"{pid}/body_idle.npz.enc"))
    assert b"JFIF" not in f.read_bytes()[:200000]                   # not readable without the key
    assert pm.list()[0].body_clips == ("idle",)
    assert len(pm.load_body_clips(pid)["idle"]) == 120
    assert pm.clear_body_clips(pid) == 1 and pm.load_body_clips(pid) == {}


# ---------------- gestures ----------------
def _pose(wrist_y, wrist_x=0.65, vis=1.0):
    p = np.zeros((33, 4), np.float32)
    p[:, 3] = 1.0
    p[L_SHOULDER, :2], p[R_SHOULDER, :2] = (0.6, 0.5), (0.2, 0.5)
    p[L_WRIST] = (wrist_x, wrist_y, 0, vis)
    p[R_WRIST] = (0.25, 0.95, 0, 1.0)
    return p


def test_gesture_detector_raise_hold_lower_and_no_flicker():
    g = GestureDetector()
    assert g.update(_pose(0.9)).name == "idle"
    names = [g.update(_pose(0.2)).name for _ in range(4)]
    assert names[:2] == ["idle", "idle"] and names[-1] == "hand"   # needs a few frames in a row
    assert g.update(_pose(0.9)).name == "hand"                      # one bad frame doesn't drop it
    for _ in range(6):
        last = g.update(_pose(0.9)).name
    assert last == "idle"
    assert g.update(_pose(0.2, vis=0.1)).name == "idle"             # unseen hand never counts


def test_gesture_detector_wave():
    g = GestureDetector()
    for i in range(20):
        st = g.update(_pose(0.2, 0.55 + 0.08 * math.sin(i * 1.3)))
    assert st.name == "wave"


def test_gesture_detector_ignores_missing_body():
    g = GestureDetector()
    assert all(g.update(None).name == "idle" for _ in range(10))


# ---------------- player ----------------
class Clock:
    def __init__(self): self.t = 0.0
    def __call__(self): return self.t


def test_player_idle_loops_without_jumps(idle_clip):
    clk = Clock()
    p = BodyPlayer({"idle": idle_clip}, clk)
    seen = []
    for _ in range(400):
        clk.t += 0.05
        kind, i, fade = p.step("hand")                  # no hand video: stays sitting
        seen.append(i)
    assert kind == "idle"
    assert max(abs(a - b) for a, b in zip(seen, seen[1:])) <= 2  # back and forth, no jump at the end
    assert max(seen) == len(idle_clip) - 1 and min(seen) == 0


def test_player_hand_rise_hold_fall_and_back(idle_clip, hand_clip):
    clk = Clock()
    p = BodyPlayer({"idle": idle_clip, "hand": hand_clip}, clk)
    clk.t += 0.05
    p.step("idle")
    clk.t += 0.05
    kind, i, fade = p.step("hand")
    assert kind == "hand" and fade is not None and fade[0] == "idle"   # smooth hand-over
    for _ in range(60):                                                   # keep the hand up 3 s
        clk.t += 0.05
        kind, i, fade = p.step("hand")
    assert kind == "hand" and abs(i - hand_clip.peak) <= 3 and "hand up" in p.state_text
    for _ in range(60):
        clk.t += 0.05
        kind, i, fade = p.step("idle")
    assert kind == "idle"


def test_player_wave_uses_hand_video_if_no_wave_video(idle_clip, hand_clip):
    clk = Clock()
    p = BodyPlayer({"idle": idle_clip, "hand": hand_clip}, clk)
    clk.t += 0.05
    assert p.step("wave")[0] == "hand"


# ---------------- engine ----------------
class NoPose:
    def process(self, rgb): return None
    def close(self): pass


def _engine(idle_clip, hand_clip=None):
    clips = {"idle": idle_clip}
    if hand_clip:
        clips["hand"] = hand_clip
    img = sample_face()
    lm = tracking.detect_once(img)
    e = FullBodyEngine(LiteWarpEngine("medium"), clips, pose_tracker=NoPose())
    e.load_reference(img, lm)
    e.set_neutral(idle_clip.face_lm[0])
    return e, lm


def test_full_body_shows_body_video_with_live_face(idle_clip):
    e, lm = _engine(idle_clip)
    assert e.name == "lite" and "Full body" in e.title
    still = idle_clip.face_lm[0]
    calm = e.render(still, EngineParams())
    assert calm.shape[:2] == idle_clip.frame(0).shape[:2]
    talk = e.render(_open_jaw(still, 14), EngineParams())
    got = tracking.detect_once(talk)
    assert got is not None
    assert tracking.metrics(got).mouth_open > tracking.metrics(tracking.detect_once(calm)).mouth_open + 0.03


def test_full_body_speed(idle_clip, hand_clip):
    e, lm = _engine(idle_clip, hand_clip)
    still = idle_clip.face_lm[0]
    for _ in range(3):
        e.render(still, EngineParams())
    t = time.perf_counter()
    for _ in range(20):
        e.render(still, EngineParams())
    ms = (time.perf_counter() - t) / 20 * 1000
    print(f"full body render: {ms:.1f} ms")
    assert ms < 60


def test_pipeline_full_body_session_and_fallback_keeps_body(idle_clip, hand_clip, monkeypatch):
    import mirrorcall.engines.full_body as FB
    from mirrorcall.pipeline import Pipeline, PipelineConfig
    from test_pipeline_ui import FakeCamera
    monkeypatch.setattr(FB, "PoseTracker", NoPose)
    img = sample_face()
    lm = tracking.detect_once(img)
    p = Pipeline(PipelineConfig(fps=20, virtual_camera=False, quality="medium"), img, lm,
                 source_factory=lambda: FakeCamera(img), body_clips={"idle": idle_clip, "hand": hand_clip})
    p.start()
    time.sleep(3)
    s = p.stats
    out, _, _ = p.latest()
    p.stop()
    assert s.error is None, s.error
    assert s.body == "sitting" and s.calibrated and s.fps > 10
    assert out is not None and out.shape == (720, 1280, 3)
