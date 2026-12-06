"""Lite engine: animates the reference photo with a face mesh driven by your live landmarks.

Why this engine: it runs in real time on an ordinary CPU (no GPU, no paid service), keeps the
photo's exact identity (every pixel comes from your photo), and follows head tilt, nods,
blinks, eyebrows, smiles and mouth movement. Limits: it bends a 2D photo, so big side turns
look flat, and the inside of the mouth is drawn, not real teeth. A GPU engine can replace it
later through the same interface.
"""
from __future__ import annotations

import math
import random
import time
from typing import Optional

import cv2
import numpy as np

from .. import tracking as T
from ..geometry import MeshWarper, apply_affine, border_points, delaunay, invert_affine, similarity, similarity3d
from .base import EngineParams, TwinEngine

QUALITY_SIZE = {"low": 448, "medium": 576, "high": 720}   # twin's working size (longest side, pixels)
# warp-map detail: full size gives clean edges between mesh triangles; "low" keeps the cheaper half-size map
MAP_SCALE = {"low": 0.5, "medium": 1.0, "high": 1.0}
# Head-only motion: the face follows the head fully; two soft rings around it follow less and
# the picture edges not at all, so shoulders and background stay still (like a real person).
RINGS = ((1.45, 0.85), (2.3, 0.30))   # (size vs. face outline, how much it follows the head)
MAX_TURN = math.radians(35)            # biggest head turn/nod shown; beyond this a flat photo can't look right
MAX_ROLL = 0.45                        # biggest sideways tilt (radians)
# mouth/eyelid drawing switches on and off at different levels (hysteresis), so tracking noise can't flicker it
MOUTH_ON, MOUTH_OFF = 0.035, 0.02
LID_ON, LID_OFF = 0.35, 0.28
# photo already shows teeth: the face mesh moves those real teeth, which looks right for smiles and
# talking. Only a really wide-open mouth gets a dark mouth with the real teeth at natural size.
TEETH_PHOTO_WIDE = 0.15

_POS = {lm: i for i, lm in enumerate(T.MESH_POINTS)}
_RIGID = [_POS[i] for i in T.RIGID_POINTS if i in _POS]
_INNER = [_POS[i] for i in T.INNER_LIPS_RING]
_UP, _LO, _ML, _MR = _POS[13], _POS[14], _POS[78], _POS[308]
_OVAL = [_POS[i] for i in T.FACE_OVAL]
_UPPER_INNER = [_POS[i] for i in (78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308)]
# eye outlines in drawing order, plus (upper lid, lower lid, corner, corner) for the opening ratio
_EYES = [
    ([_POS[i] for i in (33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7)],
     [_POS[i] for i in (33, 246, 161, 160, 159, 158, 157, 173, 133)],
     (_POS[159], _POS[145], _POS[33], _POS[133])),
    ([_POS[i] for i in (263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249)],
     [_POS[i] for i in (263, 466, 388, 387, 386, 385, 384, 398, 362)],
     (_POS[386], _POS[374], _POS[362], _POS[263])),
]


# several lip / eyelid point pairs averaged: one pair is only a few pixels apart, so 1 px of
# tracking noise made the "mouth open" and "eye closed" decisions flicker
_MOUTH_PAIRS = [(_POS[a], _POS[b]) for a, b in ((13, 14), (82, 87), (312, 317), (81, 178), (311, 402))]
_LID_PAIRS = [
    [(_POS[a], _POS[b]) for a, b in ((159, 145), (158, 153), (160, 144), (157, 154), (161, 163))],
    [(_POS[a], _POS[b]) for a, b in ((386, 374), (385, 380), (387, 373), (384, 381), (388, 390))],
]


def _pair_ratio(p, pairs, c, d) -> float:
    gap = np.mean([np.linalg.norm(p[a] - p[b]) for a, b in pairs])
    return float(gap / (np.linalg.norm(p[c] - p[d]) + 1e-6))


class LiteWarpEngine(TwinEngine):
    name = "lite"
    title = "Standard (any laptop)"
    description = "Animates your photo with a face mesh. Runs on any laptop. Free."

    def __init__(self, quality: str = "medium"):
        self.work_size = QUALITY_SIZE.get(quality, QUALITY_SIZE["medium"])
        self.map_scale = MAP_SCALE.get(quality, 1.0)
        self._ref: Optional[np.ndarray] = None
        self._r0: Optional[np.ndarray] = None
        self._d0: Optional[np.ndarray] = None
        self._d0_3d: Optional[np.ndarray] = None
        self._a = None            # similarity driver-neutral -> reference
        self._a_scale = 1.0
        self._a_angle = 0.0
        self._warper: Optional[MeshWarper] = None
        self._border: Optional[np.ndarray] = None
        self._face_size = 1.0
        self._center = np.zeros(2, np.float32)
        self._last: Optional[np.ndarray] = None
        self._mouth_rest = 0.0
        # optional side photos (multi-view): each is a small engine of its own
        self._views: list = []
        self._out_pts: Optional[np.ndarray] = None
        self._photo_yaw = 0.0
        self._y0 = 0.0            # driver's yaw when calibrated (looking straight)
        self._dmouth0 = 0.0       # driver's relaxed mouth opening
        self._ys: Optional[float] = None
        self.view_weights = {"front": 1.0}
        # "alive" idle motion when your face is not found (gentle breathing + natural blinks)
        self.idle_enabled = True
        self.clock = time.perf_counter
        self._d0_full: Optional[np.ndarray] = None
        self._last_driver: Optional[np.ndarray] = None
        self._lost_at: Optional[float] = None
        self._found_at: Optional[float] = None
        self._idle_from: Optional[np.ndarray] = None
        self._next_blink = 0.0

    # ---------- setup ----------
    def load_reference(self, rgb: np.ndarray, landmarks: np.ndarray) -> None:
        h, w = rgb.shape[:2]
        s = min(1.0, self.work_size / max(h, w))
        if s < 1.0:
            rgb = cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        h, w = rgb.shape[:2]
        pts = landmarks[T.MESH_POINTS, :2].astype(np.float32) * s
        self._ref = np.ascontiguousarray(rgb)
        self._r0 = pts
        # the photo's own 3D face shape (MediaPipe gives depth too): used to turn the face correctly
        self._r0_3d = landmarks[T.MESH_POINTS, :3].astype(np.float64) * s
        self._mouth_shown = False
        self._lids_shown = [False, False]
        self._border = border_points(w, h, per_side=4)
        self._rings = self._make_rings(pts, w, h)
        src = np.vstack([pts] + [r for r, _ in self._rings] + [self._border])
        self._warper = MeshWarper(src, delaunay(src), (w, h), map_scale=self.map_scale)
        self._face_size = float(np.linalg.norm(pts[_POS[10]] - pts[_POS[152]]))
        self._center = pts[_RIGID].mean(0)
        self._mouth_rest = self._mouth_ratio(pts)
        self._mouth_rest_avg = _pair_ratio(pts, _MOUTH_PAIRS, _ML, _MR)
        self._lid_rest = [_pair_ratio(pts, _LID_PAIRS[k], ids[2], ids[3]) for k, (_, _, ids) in enumerate(_EYES)]
        self._sig_mouth = 0.0
        self._sig_lids = [0.0, 0.0]
        # if the photo shows teeth, keep that real texture and move it with the upper lip
        self._ref_mouth = None
        if self._mouth_rest > 0.04:
            mask = np.zeros((h, w), np.uint8)
            cv2.fillPoly(mask, [np.round(pts[_INNER]).astype(np.int32)], 255)
            self._ref_mouth = (self._ref, mask, pts[_UPPER_INNER].copy())
        # eyelid skin colour for each eye, sampled just above the upper lid
        self._eye_ref = []
        for ring, upper, ids in _EYES:
            up = pts[upper]
            ew = float(np.linalg.norm(pts[ids[2]] - pts[ids[3]]))
            band = np.vstack([up, (up - [0, 0.35 * ew])[::-1]])
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [np.round(band).astype(np.int32)], 255)
            col = np.median(self._ref[m > 0], axis=0) if (m > 0).any() else np.array([180, 140, 120])
            self._eye_ref.append((self._open_ratio(pts, ids), col.astype(np.float32)))
        self._last = self._ref.copy()
        self._photo_yaw = T.metrics(landmarks).yaw
        for v in self._views:
            v["align"] = None
        if self._d0 is not None:
            self._fit_neutral()

    def _make_rings(self, pts: np.ndarray, w: int, h: int):
        """Soft rings of mesh points around the face (hair, neck) that follow the head partly."""
        oval = pts[_OVAL]
        c = oval.mean(0)
        face = float(np.linalg.norm(pts[_POS[10]] - pts[_POS[152]]))
        min_gap = 0.12 * face
        kept = [p for p in self._border]
        rings = []
        for size, follow in RINGS:
            ring = c + (oval - c) * size
            ring = ring[::2]
            ok = []
            for q in ring:
                if not (3 <= q[0] <= w - 4 and 3 <= q[1] <= h - 4):
                    continue
                if min(float(np.linalg.norm(q - k)) for k in kept) < min_gap:
                    continue
                ok.append(q)
                kept.append(q)
            if ok:
                rings.append((np.array(ok, np.float32), follow))
        return rings

    def set_neutral(self, driver_landmarks: np.ndarray) -> None:
        self._d0 = driver_landmarks[T.MESH_POINTS, :2].astype(np.float32)
        self._d0_3d = driver_landmarks[T.MESH_POINTS, :3].astype(np.float64)
        self._d0_full = driver_landmarks.astype(np.float32).copy()
        m = T.metrics(driver_landmarks)
        self._y0, self._dmouth0, self._ys = m.yaw, m.mouth_open, None
        if self._r0 is not None:
            self._fit_neutral()

    # ---------- side photos (multi-view) ----------
    _ALIGN_IDS = [_POS[i] for i in (10, 151, 9, 168, 6, 197, 195, 4, 1, 152)]  # centre line of the face
    CALIB_FRAMES = 8

    def add_view(self, rgb: np.ndarray, landmarks: np.ndarray) -> None:
        """Add a photo of the same person with the head turned to one side."""
        v = LiteWarpEngine()
        v.work_size, v.map_scale = self.work_size, 0.5   # side photo only fills the soft-edged face area
        v.load_reference(rgb, landmarks)
        self._views.append({"eng": v, "photo_yaw": T.metrics(landmarks).yaw, "frames": [], "yaws": [],
                            "cal_yaw": None, "align": None})

    @property
    def view_count(self) -> int:
        return len(self._views)

    @property
    def views_ready(self) -> int:
        return sum(1 for v in self._views if v["cal_yaw"] is not None)

    def copy_calibration_from(self, other: "LiteWarpEngine") -> None:
        if other is None or other._d0 is None:
            return
        self._d0, self._y0, self._dmouth0 = other._d0, other._y0, other._dmouth0
        self._d0_3d = other._d0_3d
        self._fit_neutral()
        for mine, old in zip(self._views, other._views):
            if old["cal_yaw"] is not None and old["eng"]._d0 is not None:
                mine["eng"]._d0 = old["eng"]._d0
                mine["eng"]._d0_3d = old["eng"]._d0_3d
                mine["eng"]._fit_neutral()
                mine["cal_yaw"] = old["cal_yaw"]

    def reset_views(self) -> None:
        for v in self._views:
            v["frames"], v["yaws"], v["cal_yaw"] = [], [], None
            v["eng"]._d0 = None

    def _align(self, v) -> np.ndarray:
        if v["align"] is None:
            v["align"], _, _ = similarity(v["eng"]._r0[self._ALIGN_IDS], self._r0[self._ALIGN_IDS])
        return v["align"]

    def _auto_calibrate(self, driver_landmarks: np.ndarray, m) -> None:
        """Learn each side photo's matching head turn the first time you turn that way, relaxed."""
        dy = m.yaw - self._y0
        relaxed = abs(m.mouth_open - self._dmouth0) < 0.04 and m.eye_open > 0.15
        for v in self._views:
            if v["cal_yaw"] is not None:
                continue
            dp = v["photo_yaw"] - self._photo_yaw
            near = abs(dp) > 0.08 and np.sign(dy) == np.sign(dp) and abs(dy - dp) < max(0.07, 0.3 * abs(dp))
            if near and relaxed:
                v["frames"].append(driver_landmarks.astype(np.float32))
                v["yaws"].append(m.yaw)
                if len(v["frames"]) >= self.CALIB_FRAMES:
                    v["eng"].set_neutral(np.mean(v["frames"], axis=0))
                    v["cal_yaw"] = float(np.mean(v["yaws"]))
                    v["frames"], v["yaws"] = [], []
            elif v["frames"] and not near:
                v["frames"], v["yaws"] = [], []

    def _weights(self, y: float):
        """Which photo(s) to show for this head turn. Blends only in a narrow band between them."""
        anchors = sorted([(self._y0, None)] + [(v["cal_yaw"], v) for v in self._views if v["cal_yaw"] is not None],
                         key=lambda a: a[0])
        if y <= anchors[0][0]:
            return [(anchors[0][1], 1.0)]
        if y >= anchors[-1][0]:
            return [(anchors[-1][1], 1.0)]
        for (pa, va), (pb, vb) in zip(anchors, anchors[1:]):
            if pa <= y <= pb:
                t = (y - pa) / max(pb - pa, 1e-6)
                t = float(np.clip((t - 0.4) / 0.2, 0.0, 1.0))
                t = t * t * (3 - 2 * t)  # smoothstep
                return [(va, 1.0 - t), (vb, t)]
        return [(None, 1.0)]

    def _fit_neutral(self):
        self._a, self._a_scale, self._a_angle = similarity(self._d0, self._r0)

    @property
    def ready(self) -> bool:
        return self._ref is not None

    @property
    def calibrated(self) -> bool:
        return self._d0 is not None and self._a is not None

    @property
    def reference_size(self):
        return None if self._ref is None else (self._ref.shape[1], self._ref.shape[0])

    @staticmethod
    def _open_ratio(p, ids) -> float:
        a, b, c, d = ids
        return float(np.linalg.norm(p[a] - p[b]) / (np.linalg.norm(p[c] - p[d]) + 1e-6))

    @staticmethod
    def _mouth_ratio(p: np.ndarray) -> float:
        return float(np.linalg.norm(p[_UP] - p[_LO]) / (np.linalg.norm(p[_ML] - p[_MR]) + 1e-6))

    # ---------- per frame ----------
    def _pose(self, driver_landmarks: np.ndarray, params: EngineParams):
        """Split the driver's movement into (expression in reference space, head rotation, scale, shift).

        Head pose is measured in 3D on points that don't move with expression. Doing it in 2D (as
        before) mistook every left/right turn and nod for a change of expression, which squeezed
        the face and changed eye/mouth size.
        """
        d3 = driver_landmarks[T.MESH_POINTS, :3].astype(np.float64)
        r, s_scale, mu0, mu1 = similarity3d(self._d0_3d[_RIGID], d3[_RIGID])
        local = ((d3 - mu1) / max(s_scale, 1e-6)) @ r + mu0 - self._d0_3d      # expression only, 3D
        rot = np.array([[math.cos(self._a_angle), -math.sin(self._a_angle)],
                        [math.sin(self._a_angle), math.cos(self._a_angle)]])
        delta = np.empty_like(local)
        delta[:, :2] = (local[:, :2] @ rot.T) * self._a_scale
        delta[:, 2] = local[:, 2] * self._a_scale
        gain = params.expression_gain if params.animate_face else 0.0
        delta *= gain
        # shape-safe limit: shrink the WHOLE expression evenly, so lips/eyes keep their shape
        limit = params.max_deform * self._face_size
        biggest = float(np.linalg.norm(delta[:, :2], axis=1).max())
        if biggest > limit:
            delta *= limit / biggest
        # head rotation, moved into the photo's frame (the photo may be tilted vs. the camera)
        a3 = np.eye(3)
        a3[:2, :2] = rot
        r_ref = a3 @ r @ a3.T
        hg = params.head_motion_gain if params.animate_face else 0.0
        rvec = cv2.Rodrigues(r_ref)[0].ravel() * hg
        rvec[:2] = np.clip(rvec[:2], -MAX_TURN, MAX_TURN)       # turn (y) and nod (x)
        rvec[2] = np.clip(rvec[2], -MAX_ROLL, MAX_ROLL)          # sideways tilt
        r_ref = cv2.Rodrigues(rvec)[0]
        scale = max(0.85, min(1.2, s_scale ** hg))
        move = ((mu1 - mu0)[:2] @ rot.T) * self._a_scale * hg
        w, h = self._ref.shape[1], self._ref.shape[0]
        move = np.clip(move, [-0.15 * w, -0.15 * h], [0.15 * w, 0.15 * h])
        return delta, r_ref, scale, move

    def target_points(self, driver_landmarks: np.ndarray, params: EngineParams):
        """Return (local mesh points in reference space, global 2x3 head transform)."""
        delta, r_ref, scale, move = self._pose(driver_landmarks, params)
        tgt = (self._r0 + delta[:, :2]).astype(np.float32)
        angle = math.atan2(r_ref[1, 0], r_ref[0, 0])
        g = cv2.getRotationMatrix2D((float(self._center[0]), float(self._center[1])),
                                    -math.degrees(angle), scale).astype(np.float32)
        g[:, 2] += move.astype(np.float32)
        return tgt, g

    def _posed_face(self, driver_landmarks: np.ndarray, params: EngineParams):
        """The photo's own 3D face with your expression, turned like your head. Returns (xy, depth)."""
        delta, r_ref, scale, move = self._pose(driver_landmarks, params)
        p = self._r0_3d + delta
        c = self._r0_3d[_RIGID].mean(0)
        q = (p - c) @ r_ref.T * scale + c
        q[:, :2] += move
        return q[:, :2].astype(np.float32), q[:, 2]

    def render(self, driver_landmarks: Optional[np.ndarray], params: EngineParams) -> np.ndarray:
        if self._ref is None:
            raise RuntimeError("No reference photo loaded")
        if not self.calibrated:
            return self._last.copy()
        driver_landmarks = self._idle_or_live(driver_landmarks)
        if driver_landmarks is None:
            return self._last.copy()
        if not self._views or not params.animate_face:
            return self._render_front(driver_landmarks, params)
        m = T.metrics(driver_landmarks)
        self._auto_calibrate(driver_landmarks, m)
        self._ys = m.yaw if self._ys is None else 0.6 * self._ys + 0.4 * m.yaw
        weights = [(v, w) for v, w in self._weights(self._ys) if w > 0.002]
        self.view_weights = {("front" if v is None else f"side{self._views.index(v) + 1}"): round(w, 2)
                             for v, w in weights}
        # The front photo always gives the body, hair and background; a side photo only
        # replaces the FACE area (soft edges), lined up with the face every frame.
        out = self._render_front(driver_landmarks, params)
        fpts = self._out_pts
        sides = [(v, wt) for v, wt in weights if v is not None]
        if not sides:
            return out
        h, w = out.shape[:2]
        acc = out.astype(np.float32)
        for v, wt in sides:
            simg = v["eng"].render(driver_landmarks, params)
            spts = v["eng"]._out_pts
            if spts is None:
                continue
            a_mat, _, _ = similarity(spts[self._ALIGN_IDS], fpts[self._ALIGN_IDS])
            aligned = cv2.warpAffine(simg, a_mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            m = self._face_mask(apply_affine(a_mat, spts), (h, w)) * wt
            acc = acc * (1 - m) + aligned.astype(np.float32) * m
        out = np.clip(acc, 0, 255).astype(np.uint8)
        self._last = out
        return out

    # ---------- alive when the face is lost ----------
    BLEND_S = 0.4                      # smooth hand-over between your face and idle motion
    _POS_EYE = _EYES[0][2]
    _LIDS = [(159, 145), (158, 153), (160, 144), (161, 163), (157, 154), (246, 7), (173, 155),
             (386, 374), (385, 380), (387, 373), (388, 390), (384, 381), (466, 249), (398, 382)]

    def _idle_or_live(self, live: Optional[np.ndarray]) -> Optional[np.ndarray]:
        now = self.clock()
        if live is not None:
            self._lost_at = None
            if self._idle_from is not None:          # face just came back: ease into it
                self._found_at, start = now, self._idle_from
                self._idle_from = None
                self._ease = start
            out = live
            if self._found_at is not None:
                a = (now - self._found_at) / self.BLEND_S
                if a >= 1:
                    self._found_at = None
                else:
                    a = a * a * (3 - 2 * a)
                    out = (1 - a) * self._ease + a * live
            self._last_driver = live
            return out
        if not self.idle_enabled or self._d0_full is None:
            return None
        if self._lost_at is None:
            self._lost_at = now
            self._next_blink = now + random.uniform(1.0, 2.5)
        idle = self._idle_driver(now)
        start = self._last_driver if self._last_driver is not None else idle
        a = min(1.0, (now - self._lost_at) / self.BLEND_S)
        a = a * a * (3 - 2 * a)
        out = (1 - a) * start + a * idle
        self._idle_from = out
        return out

    def _idle_driver(self, now: float) -> np.ndarray:
        d = self._d0_full.copy()
        pts = d[T.MESH_POINTS, :2]
        face = float(np.linalg.norm(pts[_POS[10]] - pts[_POS[152]]))
        c = d[T.RIGID_POINTS, :2].mean(0)
        # slow, small sway and breathing (never repeats exactly)
        ang = math.radians(1.1 * math.sin(now * 0.95) + 0.5 * math.sin(now * 0.37 + 1.3))
        dy = face * (0.006 * math.sin(now * 1.6))
        dx = face * (0.004 * math.sin(now * 0.53 + 0.7))
        ca, sa = math.cos(ang), math.sin(ang)
        xy = d[:, :2] - c
        d[:, 0] = c[0] + ca * xy[:, 0] - sa * xy[:, 1] + dx
        d[:, 1] = c[1] + sa * xy[:, 0] + ca * xy[:, 1] + dy
        # natural blink: about every 3-6 s, ~0.18 s long
        if now >= self._next_blink + 0.18:
            self._next_blink = now + random.uniform(3.0, 6.0)
        if self._next_blink <= now < self._next_blink + 0.18:
            t = (now - self._next_blink) / 0.18
            k = math.sin(math.pi * t)                 # close then open
            for up, lo in self._LIDS:
                d[up, :2] += k * 0.92 * (d[lo, :2] - d[up, :2])
        return d

    def _face_mask(self, pts: np.ndarray, shape) -> np.ndarray:
        h, w = shape
        oval = pts[_OVAL]
        c = oval.mean(0)
        oval = c + (oval - c) * 1.04
        mask = np.zeros((h, w), np.float32)
        cv2.fillPoly(mask, [np.round(oval).astype(np.int32)], 1.0)
        size = float(np.linalg.norm(pts[_POS[10]] - pts[_POS[152]]))
        k = max(3, int(size * 0.09) | 1)
        mask = cv2.erode(mask, np.ones((k // 2 + 1, k // 2 + 1), np.uint8))
        return cv2.GaussianBlur(mask, (k * 2 + 1, k * 2 + 1), 0)[..., None]

    def _render_front(self, driver_landmarks: np.ndarray, params: EngineParams) -> np.ndarray:
        face, depth = self._posed_face(driver_landmarks, params)
        self._out_pts = face
        # hair/neck rings follow the head's overall move (fitted on the stable points)
        g, _, _ = similarity(self._r0[_RIGID], face[_RIGID])
        ident = np.array([[1, 0, 0], [0, 1, 0]], np.float32)
        rings = [apply_affine(ident + follow * (g - ident), r) for r, follow in self._rings]
        far = float(depth.max()) + 10 * self._face_size          # rings and edges sit behind the face
        n_other = sum(len(r) for r in rings) + len(self._border)
        out = self._warper.warp(self._ref, np.vstack([face] + rings + [self._border]),
                                np.concatenate([depth, np.full(n_other, far)]))
        self._draw_mouth(out, face)
        self._draw_eyelids(out, face)
        self._last = out
        return out

    def _draw_mouth(self, img: np.ndarray, pts: np.ndarray) -> None:
        opening = self._mouth_ratio(pts) - self._mouth_rest
        # decide with a steadier signal: several lip pairs, lightly smoothed over time
        raw = _pair_ratio(pts, _MOUTH_PAIRS, _ML, _MR) - self._mouth_rest_avg
        self._sig_mouth += 0.5 * (raw - self._sig_mouth)
        self._mouth_shown = self._sig_mouth > (MOUTH_OFF if self._mouth_shown else MOUTH_ON)
        if not self._mouth_shown:
            return
        poly = np.round(pts[_INNER]).astype(np.int32)
        x, y, bw, bh = cv2.boundingRect(poly)
        pad = 4
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(img.shape[1], x + bw + pad), min(img.shape[0], y + bh + pad)
        if x1 - x0 < 3 or y1 - y0 < 3:
            return
        roi = img[y0:y1, x0:x1].astype(np.float32)
        mask = np.zeros(roi.shape[:2], np.float32)
        cv2.fillPoly(mask, [poly - [x0, y0]], 1.0)
        # dark mouth cavity: a little lighter near the top lip, darker towards the throat
        yy = np.linspace(0.0, 1.0, roi.shape[0], dtype=np.float32)[:, None, None]
        cavity = np.array((70, 32, 36), np.float32) * (1 - yy) + np.array((28, 10, 14), np.float32) * yy
        cavity = np.broadcast_to(cavity, roi.shape).copy()
        mask = cv2.GaussianBlur(mask, (5, 5), 0)
        if self._ref_mouth is not None:
            extra = opening - TEETH_PHOTO_WIDE
            if extra <= 0:
                return          # smiles/talking: the photo's own teeth, moved by the face mesh, look right
            # wide open: dark mouth behind, real teeth at their natural size hanging from the upper lip
            src_img, src_mask, src_up = self._ref_mouth
            m_aff, _, _ = similarity(src_up, pts[_UPPER_INNER])
            m_aff[:, 2] -= (x0, y0)
            size = (x1 - x0, y1 - y0)
            teeth = cv2.warpAffine(src_img, m_aff, size, flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
            tmask = cv2.warpAffine(src_mask, m_aff, size, flags=cv2.INTER_LINEAR).astype(np.float32) / 255
            tmask = cv2.GaussianBlur(tmask, (3, 3), 0)[..., None]
            cavity = cavity * (1 - tmask) + teeth * tmask
            strength = float(np.clip(extra / 0.08, 0.0, 1.0))
        else:
            cavity = self._synthetic_teeth(cavity, pts, opening, x0, y0)
            strength = float(np.clip((opening - MOUTH_OFF) / 0.06, 0.0, 1.0))
        m = (mask * strength)[..., None]
        img[y0:y1, x0:x1] = (roi * (1 - m) + cavity * m).astype(np.uint8)

    @staticmethod
    def _synthetic_teeth(cavity: np.ndarray, pts: np.ndarray, opening: float, x0: int, y0: int) -> np.ndarray:
        """Draw soft upper teeth (and lower teeth / tongue when wide open) inside the mouth."""
        h, w = cavity.shape[:2]
        up = pts[_UPPER_INNER] - [x0, y0]
        lo_ids = [_POS[i] for i in (78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308)]
        lo = pts[lo_ids] - [x0, y0]
        mw = float(np.linalg.norm(pts[_ML] - pts[_MR]))
        gap = float(np.linalg.norm(pts[_UP] - pts[_LO]))
        th = float(np.clip(gap * 0.42, 1.5, mw * 0.11))
        xs = np.arange(w, dtype=np.float32)[None, :]
        cx = float(up[:, 0].mean())
        half = max(mw / 2, 1.0)
        # shade: teeth darker towards the mouth corners (they go back into the mouth)
        side = np.clip(1.0 - np.abs(xs - cx) / half, 0, 1) ** 0.6
        base = np.array((232, 224, 208), np.float32)

        def band(edge, height, strength, lower=False):
            m = np.zeros((h, w), np.float32)
            far = edge + [0, -height if lower else height]
            poly = np.vstack([edge, far[::-1]])
            cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 1.0)
            m = cv2.GaussianBlur(m, (3, 3), 0)
            # faint lines between teeth near the centre
            lines = np.ones((h, w), np.float32)
            tooth = max(mw / 9.0, 2.0)
            for k in range(-3, 4):
                xk = int(round(cx + (k + 0.5) * tooth))
                if 0 <= xk < w:
                    lines[:, xk:xk + 1] = 0.9
            shade = (0.55 + 0.45 * side) * lines
            col = base[None, None, :] * shade[..., None]
            a = (m * strength)[..., None]
            return col, a

        out = cavity
        col, a = band(up, th, min(1.0, (opening - 0.03) / 0.05))
        out = out * (1 - a) + col * a
        if opening > 0.16:  # wide open: a little of the lower teeth and the tongue
            col, a = band(lo, th * 0.45, min(0.5, (opening - 0.16) / 0.12), lower=True)
            out = out * (1 - a) + col * 0.85 * a
            tongue = np.zeros((h, w), np.float32)
            c = lo.mean(0) + [0, -gap * 0.18]
            cv2.ellipse(tongue, (int(c[0]), int(c[1])), (max(2, int(mw * 0.28)), max(1, int(gap * 0.22))),
                        0, 180, 360, 1.0, -1, cv2.LINE_AA)
            tongue = cv2.GaussianBlur(tongue, (5, 5), 0)[..., None] * min(0.7, (opening - 0.16) / 0.12)
            out = out * (1 - tongue) + np.array((150, 72, 78), np.float32) * tongue
        return out

    def _draw_eyelids(self, img: np.ndarray, pts: np.ndarray) -> None:
        """When the eye closes, cover the squeezed eyeball with eyelid skin and a lash line."""
        for k, ((ring, upper, ids), (ref_open, skin)) in enumerate(zip(_EYES, self._eye_ref)):
            if ref_open < 1e-3:
                continue
            closure = 1.0 - self._open_ratio(pts, ids) / ref_open
            raw = 1.0 - _pair_ratio(pts, _LID_PAIRS[k], ids[2], ids[3]) / max(self._lid_rest[k], 1e-6)
            self._sig_lids[k] += 0.5 * (raw - self._sig_lids[k])
            self._lids_shown[k] = self._sig_lids[k] > (LID_OFF if self._lids_shown[k] else LID_ON)
            if not self._lids_shown[k]:
                continue
            a = float(np.clip((closure - LID_OFF) / 0.45, 0.0, 1.0))
            poly = pts[ring]
            ew = float(np.linalg.norm(pts[ids[2]] - pts[ids[3]]))
            # grow the outline a little so no white of the eye peeks through
            c = poly.mean(0)
            grown = c + (poly - c) * [1.08, 1.0 + 0.6 * a] + [0, -0.02 * ew]
            x, y, bw, bh = cv2.boundingRect(np.round(grown).astype(np.int32))
            pad = 4
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(img.shape[1], x + bw + pad), min(img.shape[0], y + bh + pad)
            if x1 - x0 < 3 or y1 - y0 < 3:
                continue
            roi = img[y0:y1, x0:x1].astype(np.float32)
            mask = np.zeros(roi.shape[:2], np.float32)
            cv2.fillPoly(mask, [np.round(grown - [x0, y0]).astype(np.int32)], 1.0)
            mask = cv2.GaussianBlur(mask, (5, 5), 0)[..., None] * a
            lid = np.broadcast_to(skin, roi.shape)
            roi = roi * (1 - mask) + lid * mask
            # lash line along the lower lid
            lower = np.round(poly[[0] + list(range(len(ring) - 1, len(upper) - 2, -1))] - [x0, y0]).astype(np.int32)
            lash = np.zeros(roi.shape[:2], np.float32)
            cv2.polylines(lash, [lower], False, 1.0, max(1, int(ew * 0.05)), cv2.LINE_AA)
            lash = cv2.GaussianBlur(lash, (3, 3), 0)[..., None] * a * 0.8
            roi = roi * (1 - lash) + np.array((45, 30, 28), np.float32) * lash
            img[y0:y1, x0:x1] = np.clip(roi, 0, 255).astype(np.uint8)
