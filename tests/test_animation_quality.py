"""Animation quality checks (Phase 0): they measure the distortion problems found in the audit,
so a change can only be accepted if it keeps these numbers good.

- A head turn or nod must NOT be read as a change of expression (that squeezed the face).
- Talking (jaw moving) must NOT be read as a head movement (that made the face bob).
- Where part of the face goes behind another part, the nearer part must be drawn on top.
- Tracking noise must not make the drawn mouth/eyelids flicker on and off.
- Hitting the movement limit must shrink the expression evenly, not bend its shape.
"""
import math

import cv2
import numpy as np
import pytest

from mirrorcall import tracking as T
from mirrorcall.engines import EngineParams
from mirrorcall.engines.lite_warp import LiteWarpEngine
from mirrorcall.filters import OneEuroFilter, smoothing_to_params
from mirrorcall.geometry import MeshWarper

from test_engine import _open_jaw


@pytest.fixture
def eng(face):
    img, lm = face
    e = LiteWarpEngine("high")
    e.load_reference(img, lm)
    e.set_neutral(lm)
    return e


def _face_h(lm):
    return float(np.linalg.norm(lm[10, :2] - lm[152, :2]))


def _turn3d(lm, yaw=0.0, pitch=0.0):
    """Exact 3D head turn of the landmarks (no expression change at all)."""
    y, x = math.radians(yaw), math.radians(pitch)
    ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    rx = np.array([[1, 0, 0], [0, math.cos(x), -math.sin(x)], [0, math.sin(x), math.cos(x)]])
    c = lm[T.RIGID_POINTS].mean(0)
    return ((lm - c) @ (rx @ ry).T + c).astype(np.float32)


def _false_expression(eng, driver):
    tgt, _ = eng.target_points(driver, EngineParams())
    return np.linalg.norm(tgt - eng._r0, axis=1) / eng._face_size * 100


@pytest.mark.parametrize("yaw,pitch", [(20, 0), (-25, 0), (0, 15), (20, 10)])
def test_exact_head_turn_is_not_expression(eng, face, yaw, pitch):
    err = _false_expression(eng, _turn3d(face[1], yaw, pitch))
    assert err.max() < 0.5, f"head turn read as expression: {err.max():.1f}% of face height"


@pytest.mark.parametrize("deg", [15, -15])
def test_tracked_head_turn_is_mostly_not_expression(eng, turn_face, deg):
    """Same check through real MediaPipe tracking (noisy). Old engine: 12-13%. New: about 3-6%."""
    _, drv = turn_face(deg)
    assert drv is not None
    err = _false_expression(eng, drv)
    assert err.max() < 8.0, f"{err.max():.1f}%"
    assert err.mean() < 2.0, f"{err.mean():.2f}%"


def test_talking_does_not_move_the_head(eng, face):
    _, r, scale, move = eng._pose(_open_jaw(face[1], 20), EngineParams())
    assert np.degrees(np.linalg.norm(cv2.Rodrigues(r)[0])) < 0.2
    assert abs(scale - 1.0) < 0.01
    assert np.linalg.norm(move) < 1.0


def test_turned_face_keeps_eye_and_mouth_size(eng, face):
    """The old engine changed eye opening by +15% at a 20 degree turn."""
    e = (eng._POS_EYE)
    tgt, _ = eng.target_points(_turn3d(face[1], 20), EngineParams())
    assert abs(eng._open_ratio(tgt, e) / eng._open_ratio(eng._r0, e) - 1) < 0.02
    assert abs(eng._mouth_ratio(tgt) - eng._mouth_ratio(eng._r0)) < 0.005


def test_nearer_triangle_is_drawn_on_top():
    img = np.zeros((40, 40, 3), np.uint8)
    img[:, :20] = (255, 0, 0)      # left half red
    img[:, 20:] = (0, 0, 255)      # right half blue
    src = np.array([[2, 2], [18, 2], [10, 18], [22, 2], [38, 2], [30, 18]], np.float32)
    tris = np.array([[0, 1, 2], [3, 4, 5]], np.int32)
    w = MeshWarper(src, tris, (40, 40), map_scale=1.0)
    dst = np.array([[10, 10], [30, 10], [20, 30]] * 2, np.float32)   # both land on the same spot
    near_red = w.warp(img, dst, depth=np.array([0, 0, 0, 5, 5, 5], np.float32))
    near_blue = w.warp(img, dst, depth=np.array([5, 5, 5, 0, 0, 0], np.float32))
    assert near_red[16, 20, 0] > 200 and near_red[16, 20, 2] < 50
    assert near_blue[16, 20, 2] > 200 and near_blue[16, 20, 0] < 50


def test_still_face_with_tracking_noise_does_not_flicker(eng, face):
    lm = face[1]
    rng = np.random.default_rng(1)
    f = OneEuroFilter(*smoothing_to_params(0.5))
    shown = []
    for i in range(200):
        noisy = lm.copy()
        noisy[:, :2] += rng.normal(0, 1.0, noisy[:, :2].shape).astype(np.float32)   # ~1 px webcam noise
        eng.render(f(noisy, i / 20), EngineParams())
        shown.append((eng._mouth_shown, tuple(eng._lids_shown)))
    changes = sum(a != b for a, b in zip(shown, shown[1:]))
    assert changes <= 2, f"mouth/eyelid drawing switched {changes} times on a still face"


def test_movement_limit_keeps_expression_shape(eng, face):
    lm = _open_jaw(face[1], 30)
    free = eng._pose(lm, EngineParams(max_deform=10.0))[0][:, :2]
    limited = eng._pose(lm, EngineParams(max_deform=0.05))[0][:, :2]
    k = np.linalg.norm(limited) / np.linalg.norm(free)
    assert k < 1.0
    assert np.allclose(limited, free * k, atol=0.05), "limit must shrink evenly, not bend the shape"


def test_calibration_check(face, rotate):
    from mirrorcall.pipeline import calibration_problem
    img, lm = face
    assert calibration_problem([lm] * 10) is None
    assert "mouth" in calibration_problem([_open_jaw(lm, 30)] * 10)
    moving = [lm + np.float32([i * 4, 0, 0]) for i in range(10)]
    assert "still" in calibration_problem(moving)


def test_cloud_lag_holds_voice_not_video():
    """Cloud Face: the face comes back late (network + GPU), so the voice must wait for it."""
    from mirrorcall.sync import SyncClock
    s = SyncClock()
    s.set_audio_latency(0.04)
    assert s.audio_hold_s == 0.0 and abs(s.pop_delay_s - 0.04) < 1e-9     # local engine: as before
    for _ in range(50):
        s.observe_engine_lag(0.18)
    assert abs(s.audio_hold_s - 0.14) < 0.01      # voice waits for the late face
    assert s.pop_delay_s == 0.0                    # and video is not held on top of that
    for _ in range(200):
        s.observe_engine_lag(2.0)
    assert s.audio_hold_s == SyncClock.MAX_AUDIO_HOLD_S   # never an unusable delay


def test_audio_delay_line():
    from mirrorcall.audio import AudioRouter, BLOCK, SAMPLE_RATE
    a = AudioRouter(None, None, processing=False)
    a.set_delay(0.02)
    d = int(0.02 * SAMPLE_RATE)
    x = np.arange(BLOCK * 4, dtype=np.float32)
    out = np.concatenate([a._delayed(x[i:i + BLOCK]) for i in range(0, len(x), BLOCK)])
    assert np.array_equal(out[d:], x[:-d])


def test_smiling_photo_wider_smile_has_no_dark_band(eng, face):
    """Photo already shows teeth; driver smiles wider. Old engine painted a dark purple band
    over the lower mouth (seen in the real-model comparison). The real teeth must stay visible."""
    from mirrorcall.engines.lite_warp import _INNER
    assert eng._ref_mouth is not None                  # the sample photo shows teeth
    out = eng.render(_open_jaw(face[1], 8), EngineParams())
    poly = np.round(eng._out_pts[_INNER]).astype(np.int32)
    m = np.zeros(out.shape[:2], np.uint8)
    cv2.fillPoly(m, [poly], 1)
    inside = out[m > 0].astype(float)
    assert inside.mean() > 140, f"mouth went dark: {inside.mean():.0f}"   # old engine: 116, fixed: 168
