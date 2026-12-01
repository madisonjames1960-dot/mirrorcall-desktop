"""Tests for the Lite twin engine: identity, head motion, mouth, eyes, speed, stability."""
import time

import numpy as np
import pytest

from mirrorcall import tracking
from mirrorcall.engines import EngineParams, EngineUnavailable, create
from mirrorcall.engines.lite_warp import LiteWarpEngine
from mirrorcall.geometry import similarity


@pytest.fixture
def engine(face):
    img, lm = face
    e = LiteWarpEngine("medium")
    e.load_reference(img, lm)
    e.set_neutral(lm)
    return e


def test_neutral_face_keeps_identity(engine, face):
    out = engine.render(face[1], EngineParams())
    diff = np.abs(out.astype(int) - engine._ref.astype(int)).mean()
    assert diff < 1.0, diff  # same face, no distortion


@pytest.mark.parametrize("deg", [-12, -6, 6, 12])
def test_head_tilt_is_followed(engine, face, rotate, deg):
    img, lm = face
    drv = tracking.detect_once(rotate(img, deg))
    out = engine.render(drv, EngineParams())
    got = tracking.detect_once(out)
    assert got is not None, "twin must still look like a face"
    _, _, a_drv = similarity(lm[tracking.MESH_POINTS, :2], drv[tracking.MESH_POINTS, :2])
    _, _, a_out = similarity(lm[tracking.MESH_POINTS, :2], got[tracking.MESH_POINTS, :2])
    assert abs(np.degrees(a_drv - a_out)) < 2.0


def test_head_motion_can_be_turned_off(engine, face, rotate):
    img, lm = face
    drv = tracking.detect_once(rotate(img, 10))
    out = engine.render(drv, EngineParams(head_motion_gain=0, animate_face=True))
    got = tracking.detect_once(out)
    _, _, a = similarity(lm[tracking.MESH_POINTS, :2], got[tracking.MESH_POINTS, :2])
    assert abs(np.degrees(a)) < 2.0


def _open_jaw(lm, px=16):
    out = lm.copy()
    y13 = lm[13, 1]
    yc = lm[[61, 291], 1].mean()
    w = np.clip((lm[:, 1] - yc) / 12.0, 0, 1)
    w[lm[:, 1] < y13 + 1] = 0
    out[:, 1] += px * w
    return out


def test_mouth_opens_and_is_detected_open(engine, face):
    img, lm = face
    out = engine.render(_open_jaw(lm, 18), EngineParams())
    got = tracking.detect_once(out)
    assert got is not None
    assert tracking.metrics(got).mouth_open > tracking.metrics(lm).mouth_open + 0.05


def test_eyes_close_on_blink(engine, face):
    img, lm = face
    drv = lm.copy()
    for eye in (tracking.RIGHT_EYE, tracking.LEFT_EYE):
        cy = lm[eye, 1].mean()
        drv[eye, 1] = cy + (lm[eye, 1] - cy) * 0.1
    out = engine.render(drv, EngineParams())
    got = tracking.detect_once(out)
    assert got is not None
    assert tracking.metrics(got).eye_open < tracking.metrics(lm).eye_open * 0.75


def test_no_face_holds_last_frame_when_idle_is_off(engine, face):
    engine.idle_enabled = False
    a = engine.render(face[1], EngineParams())
    b = engine.render(None, EngineParams())
    assert np.array_equal(a, b)


class _Clock:
    def __init__(self): self.t = 100.0
    def __call__(self): return self.t


def test_face_lost_twin_stays_alive(engine, face):
    """No face: gentle breathing/sway and a blink, never a frozen picture."""
    clock = _Clock(); engine.clock = clock
    engine.render(face[1], EngineParams())
    frames, eye_open = [], []
    for i in range(160):                       # 8 seconds at 20 fps
        clock.t += 0.05
        out = engine.render(None, EngineParams())
        frames.append(out)
        pts = engine._out_pts
        eye_open.append(engine._open_ratio(pts, (engine._POS_EYE)))
    moves = [np.abs(a.astype(int) - b.astype(int)).mean() for a, b in zip(frames, frames[1:])]
    assert sum(m > 0.05 for m in moves) > 100, "twin should keep moving gently"
    assert max(moves) < 6, "idle motion must be gentle"
    assert min(eye_open) < 0.5 * max(eye_open), "twin should blink by itself"
    got = tracking.detect_once(frames[-1])
    assert got is not None, "still a clear face"


def test_face_returns_smoothly(engine, face, rotate):
    clock = _Clock(); engine.clock = clock
    img, lm = face
    engine.render(lm, EngineParams())
    for _ in range(40):
        clock.t += 0.05
        engine.render(None, EngineParams())
    tilted = tracking.detect_once(rotate(img, 12))
    clock.t += 0.05
    first = engine._out_pts.copy()
    engine.render(tilted, EngineParams())
    step1 = np.abs(engine._out_pts - first).max()
    for _ in range(12):
        clock.t += 0.05
        engine.render(tilted, EngineParams())
    full = np.abs(engine._out_pts - first).max()
    assert step1 < 0.5 * full, "no sudden jump when the face comes back"


def test_huge_movement_is_clamped(engine, face):
    lm = face[1].copy()
    lm[tracking.LIPS, 1] += 300  # nonsense input
    out = engine.render(lm, EngineParams())
    assert out.shape == engine._ref.shape
    assert tracking.detect_once(out) is not None  # still a face, not torn apart


def test_render_speed(engine, face):
    p = EngineParams()
    lm = _open_jaw(face[1], 10)
    engine.render(lm, p)
    t = time.perf_counter()
    for _ in range(30):
        engine.render(lm, p)
    ms = (time.perf_counter() - t) / 30 * 1000
    assert ms < 60, f"render too slow: {ms:.1f} ms"


def test_planned_gpu_engine_is_honestly_unavailable():
    with pytest.raises(EngineUnavailable):
        create("liveportrait")


# ---------------- side photos (multi-view) ----------------
def _yaw(img):
    lm = tracking.detect_once(img)
    assert lm is not None, "twin must still look like a face"
    return tracking.metrics(lm).yaw


def test_side_photo_is_used_when_turning(face, turn_face):
    img, lm = face
    side_img, side_lm = turn_face(25)
    plain = LiteWarpEngine("medium"); plain.load_reference(img, lm); plain.set_neutral(lm)
    multi = LiteWarpEngine("medium"); multi.load_reference(img, lm); multi.set_neutral(lm)
    multi.add_view(side_img, side_lm)
    assert multi.view_count == 1 and multi.views_ready == 0

    drv = turn_face(25)[1]
    for _ in range(LiteWarpEngine.CALIB_FRAMES + 2):     # turn the head and hold, relaxed
        out = multi.render(drv, EngineParams())
    assert multi.views_ready == 1, "side photo should calibrate by itself"
    assert multi.view_weights == {"side1": 1.0}
    want = tracking.metrics(drv).yaw
    got_multi = _yaw(multi.render(drv, EngineParams()))
    got_plain = _yaw(plain.render(drv, EngineParams()))
    # the side photo shows the real turned face; the single photo can only bend sideways a little
    assert abs(got_multi - want) < abs(got_plain - want)
    assert abs(got_multi - want) < 0.25

    # back to the front: front photo again, unchanged identity
    for _ in range(6):
        out = multi.render(lm, EngineParams())
    assert multi.view_weights == {"front": 1.0}
    assert np.abs(out.astype(int) - multi._ref.astype(int)).mean() < 1.5


def test_side_photos_blend_smoothly(face, turn_face):
    img, lm = face
    e = LiteWarpEngine("medium"); e.load_reference(img, lm); e.set_neutral(lm)
    e.add_view(*turn_face(25))
    e.add_view(*turn_face(-25))
    for deg in (25, -25):
        for _ in range(LiteWarpEngine.CALIB_FRAMES + 2):
            e.render(turn_face(deg)[1], EngineParams())
    assert e.views_ready == 2
    seen_blend = False
    for deg in (0, 4, 8, 12, 16, 20, 25):
        for _ in range(4):
            out = e.render(turn_face(deg)[1], EngineParams())
        assert tracking.detect_once(out) is not None
        assert abs(sum(e.view_weights.values()) - 1.0) < 0.02
        seen_blend |= len(e.view_weights) == 2
    assert seen_blend, "between front and side the two photos should cross-fade"


def test_side_photo_waits_until_relaxed(face, turn_face):
    img, lm = face
    e = LiteWarpEngine("medium"); e.load_reference(img, lm); e.set_neutral(lm)
    e.add_view(*turn_face(25))
    talking = _open_jaw(turn_face(25)[1], 18)
    for _ in range(LiteWarpEngine.CALIB_FRAMES + 4):
        e.render(talking, EngineParams())
    assert e.views_ready == 0      # mouth open: not a neutral sample
    assert e.view_weights in ({"front": 1.0},) or "side1" not in e.view_weights


def test_synthetic_teeth_when_photo_mouth_closed(engine, face):
    img, lm = face
    engine._ref_mouth = None          # pretend the photo has a closed mouth (no real teeth)
    out = engine.render(_open_jaw(lm, 22), EngineParams())
    pts = engine.target_points(_open_jaw(lm, 22), EngineParams())[0]
    up = pts[[tracking.MESH_POINTS.index(i) for i in (13,)]][0]
    x, y = int(up[0]), int(up[1]) + 2
    patch = out[y:y + 3, x - 3:x + 4].reshape(-1, 3).mean(0)
    assert patch.mean() > 120, f"bright teeth expected just below the upper lip, got {patch}"


def test_multiview_speed(face, turn_face):
    img, lm = face
    e = LiteWarpEngine("medium"); e.load_reference(img, lm); e.set_neutral(lm)
    e.add_view(*turn_face(25))
    for _ in range(LiteWarpEngine.CALIB_FRAMES + 2):
        e.render(turn_face(25)[1], EngineParams())
    mid = turn_face(12)[1]
    for _ in range(3):
        e.render(mid, EngineParams())
    t = time.perf_counter()
    for _ in range(10):
        e.render(mid, EngineParams())
    ms = (time.perf_counter() - t) * 100
    print(f"multi-view blend render: {ms:.1f} ms")
    assert ms < 60
