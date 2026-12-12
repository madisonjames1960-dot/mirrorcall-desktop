"""Body styling for Face Swap: skin that matches the chosen face, and a new outfit, live.

How it works (every picture, on the normal processor):
1. MediaPipe Pose finds shoulders, elbows, wrists, hips and a person outline.
2. Skin: pixels on the person with the real skin colour (learned from the real face) are
   recoloured to the chosen face's skin colour - neck, arms and hands match the new face.
3. Outfit: the chosen outfit is drawn in a body-shaped template, fitted to the shoulders and hips
   (body) and to each arm (sleeves), then lit with the folds and shadows of the real clothes.
   Old clothes left outside the template are covered with the outfit's fabric. Hands stay on top.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

# ---------- canonical outfit canvas ----------
CW, CH = 400, 640
C_SL, C_SR = (100.0, 140.0), (300.0, 140.0)       # shoulders (image-left, image-right)
C_HL, C_HR = (112.0, 560.0), (288.0, 560.0)       # hips
SLEEVE_W, SLEEVE_H = 120, 300                     # canonical sleeve piece (along the arm = height)

# face outline from the face tracker's 478 points (jaw, cheeks, forehead)
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
             148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]

# pose landmark ids (MediaPipe)
NOSE, L_EYE, R_EYE, L_EAR, R_EAR, M_L, M_R = 0, 2, 5, 7, 8, 9, 10
SH_L, SH_R, EL_L, EL_R, WR_L, WR_R = 11, 12, 13, 14, 15, 16
HAND_L, HAND_R = (15, 17, 19, 21), (16, 18, 20, 22)
HIP_L, HIP_R = 23, 24


# ---------- fabrics (procedural, tileable) ----------
def _noise(h, w, amp, seed, blur=0.0):
    r = np.random.default_rng(seed).normal(0, amp, (h, w)).astype(np.float32)
    if blur:
        r = cv2.GaussianBlur(r, (0, 0), blur)
    return r


def fabric(name: str, h: int = 256, w: int = 256, seed: int = 1) -> np.ndarray:
    """RGB uint8 fabric tile."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    def solid(c, amp=6.0, blur=0.6):
        t = np.empty((h, w, 3), np.float32)
        t[:] = c
        return t + _noise(h, w, amp, seed, blur)[..., None]
    if name == "charcoal_wool":
        t = solid((58, 60, 66), 7)
        t += (np.sin((xx + yy) * 0.9) * 3 + np.sin((xx - yy) * 0.9) * 3)[..., None]   # fine twill
    elif name == "navy_wool":
        t = solid((28, 38, 70), 6)
        t += (np.sin((xx + yy) * 0.9) * 2.5)[..., None]
    elif name == "white_cotton":
        t = solid((236, 236, 232), 4)
    elif name == "black_cloth":
        t = solid((22, 22, 25), 5)
    elif name == "heather_grey":
        t = solid((150, 150, 154), 14, 0.5)
    elif name == "denim":
        t = solid((58, 88, 130), 9)
        t += (np.sin((xx * 0.7 + yy * 1.4)) * 9)[..., None]
        t[..., :] += (_noise(h, w, 6, seed + 3, 3) )[..., None]
    elif name == "cream_brocade":
        t = solid((226, 214, 190), 4)
        pat = (np.sin(xx / 9.0) * np.sin(yy / 9.0)) + 0.6 * np.sin((xx + yy) / 13.0)
        t += (pat * 7)[..., None]
    elif name == "sky_brocade":
        t = solid((150, 190, 222), 4)
        pat = (np.sin(xx / 9.0) * np.sin(yy / 9.0)) + 0.6 * np.sin((xx + yy) / 13.0)
        t += (pat * 7)[..., None]
    elif name == "aso_oke":
        t = solid((120, 24, 40), 6)
        stripe = ((xx // 6) % 7 < 2)
        t[stripe] = (212, 168, 60)
        t += _noise(h, w, 8, seed + 2, 0.4)[..., None]
    elif name == "ankara":
        t = np.empty((h, w, 3), np.float32)
        t[:] = (236, 120, 24)
        cell = 64
        img = np.ascontiguousarray(t.astype(np.uint8))
        for cy in range(cell // 2, h + cell, cell):
            for cx in range(cell // 2, w + cell, cell):
                off = (cy // cell) % 2 * cell // 2
                x = cx + off
                cv2.circle(img, (x, cy), 26, (16, 120, 128), -1, cv2.LINE_AA)
                cv2.circle(img, (x, cy), 18, (250, 206, 40), -1, cv2.LINE_AA)
                cv2.circle(img, (x, cy), 9, (150, 20, 80), -1, cv2.LINE_AA)
                pts = np.array([[x - cell // 2, cy], [x - cell // 4, cy - 10], [x, cy - cell // 2]], np.int32)
                cv2.polylines(img, [pts], False, (30, 30, 30), 2, cv2.LINE_AA)
        # make it tile: wrap edges
        t = img.astype(np.float32) + _noise(h, w, 5, seed, 0.6)[..., None]
    else:
        t = solid((128, 128, 128))
    return np.clip(t, 0, 255).astype(np.uint8)


def tile_to(tex: np.ndarray, h: int, w: int, scale: float = 1.0) -> np.ndarray:
    if scale != 1.0:
        tex = cv2.resize(tex, (max(8, int(tex.shape[1] * scale)), max(8, int(tex.shape[0] * scale))),
                         interpolation=cv2.INTER_AREA)
    ry, rx = h // tex.shape[0] + 1, w // tex.shape[1] + 1
    return np.tile(tex, (ry, rx, 1))[:h, :w]


# ---------- outfits ----------
@dataclass
class Piece:
    rgb: np.ndarray      # HxWx3 uint8
    alpha: np.ndarray    # HxW float32 0..1


@dataclass
class Outfit:
    key: str
    title: str
    torso: Piece
    upper: Piece                      # sleeve shoulder->elbow
    lower: Optional[Piece]            # sleeve elbow->wrist (None = short sleeves)
    sleeve_width: float               # sleeve width as a share of shoulder width
    loose: bool = False               # wide outfit (agbada): allowed outside the body outline
    main_fabric: str = ""


def _poly(img, pts, color, alpha=None):
    p = np.array(pts, np.int32)
    cv2.fillPoly(img, [p], color, cv2.LINE_AA)
    if alpha is not None:
        cv2.fillPoly(alpha, [p], 1.0, cv2.LINE_AA)


def _torso_shape(flare: float = 0.0, top_extra: float = 0.0) -> np.ndarray:
    """Outline of the upper garment on the canonical canvas (shoulders y=140, hips y=560)."""
    f = flare * 120
    return np.array([[56 - top_extra, 150], [96, 112], [150, 100], [250, 100], [304, 112],
                     [344 + top_extra, 150], [338 + f * 0.4, 330], [330 + f, 640], [70 - f, 640],
                     [62 - f * 0.4, 330]], np.float32)


def _sleeve(fab: np.ndarray, width_top: float = 1.0, width_bottom: float = 0.82, cuff=None) -> Piece:
    rgb = tile_to(fab, SLEEVE_H, SLEEVE_W, 0.6)
    a = np.zeros((SLEEVE_H, SLEEVE_W), np.float32)
    wt, wb = SLEEVE_W * width_top / 2, SLEEVE_W * width_bottom / 2
    c = SLEEVE_W / 2
    pts = [[c - wt, 0], [c + wt, 0], [c + wb, SLEEVE_H], [c - wb, SLEEVE_H]]
    cv2.fillPoly(a, [np.array(pts, np.int32)], 1.0, cv2.LINE_AA)
    rgb = rgb.copy()
    if cuff is not None:
        cv2.rectangle(rgb, (0, SLEEVE_H - 26), (SLEEVE_W, SLEEVE_H), cuff, -1)
    # soft round edge along the arm (looks like a tube, not a flat strip)
    xs = np.abs(np.arange(SLEEVE_W, dtype=np.float32) - c) / max(wt, wb)
    roll = np.clip(1.0 - 0.28 * xs ** 2, 0.6, 1.0)
    rgb = np.clip(rgb.astype(np.float32) * roll[None, :, None], 0, 255).astype(np.uint8)
    return Piece(rgb, a)


def _torso_piece(fab: np.ndarray, shape: np.ndarray, scale: float = 0.7) -> Tuple[np.ndarray, np.ndarray]:
    rgb = tile_to(fab, CH, CW, scale).copy()
    a = np.zeros((CH, CW), np.float32)
    cv2.fillPoly(a, [shape.astype(np.int32)], 1.0, cv2.LINE_AA)
    return rgb, a


def _neck_hole(a: np.ndarray, kind: str = "round") -> None:
    """Cut the neck opening (skin of the neck shows there)."""
    if kind == "round":
        cv2.ellipse(a, (200, 100), (52, 30), 0, 0, 360, 0.0, -1, cv2.LINE_AA)


def build_outfit(key: str, fabric_override: Optional[np.ndarray] = None) -> Outfit:
    """Draw one outfit on the canonical canvas."""
    spec = OUTFITS[key]
    fab = fabric_override if fabric_override is not None else fabric(spec["fabric"])
    dark = (25, 25, 28)
    gold = (206, 162, 64)
    if key == "suit":
        shape = _torso_shape()
        rgb, a = _torso_piece(fab, shape)
        # shirt V and tie
        shirt = np.array([[160, 100], [240, 100], [200, 330]], np.int32)
        cv2.fillPoly(rgb, [shirt], (236, 236, 232), cv2.LINE_AA)
        cv2.fillPoly(rgb, [np.array([[190, 112], [210, 112], [214, 150], [200, 160], [186, 150]], np.int32)],
                     (110, 22, 34), cv2.LINE_AA)
        cv2.fillPoly(rgb, [np.array([[186, 150], [214, 150], [222, 300], [200, 330], [178, 300]], np.int32)],
                     (128, 26, 40), cv2.LINE_AA)
        # collar points + lapels
        for sx in (-1, 1):
            c = lambda x: 200 + sx * x
            cv2.fillPoly(rgb, [np.array([[c(40), 100], [c(14), 108], [c(30), 140]], np.int32)], (225, 225, 220), cv2.LINE_AA)
            cv2.line(rgb, (c(40), 100), (c(2), 330), dark, 3, cv2.LINE_AA)          # jacket edge
            cv2.line(rgb, (c(70), 105), (c(48), 210), dark, 2, cv2.LINE_AA)         # lapel notch line
            cv2.line(rgb, (c(48), 210), (c(14), 300), dark, 2, cv2.LINE_AA)
            cv2.line(rgb, (c(120), 420), (c(60), 420), dark, 2, cv2.LINE_AA)        # pocket
        cv2.line(rgb, (200, 330), (204, 640), dark, 2, cv2.LINE_AA)                 # front closure
        for y in (380, 460):
            cv2.circle(rgb, (206, y), 6, (30, 30, 32), -1, cv2.LINE_AA)
        upper, lower = _sleeve(fab), _sleeve(fab, 0.86, 0.76, cuff=None)
        return Outfit(key, spec["title"], Piece(rgb, a), upper, lower, 0.42, main_fabric=spec["fabric"])
    if key == "blazer":
        shape = _torso_shape()
        rgb, a = _torso_piece(fab, shape)
        shirt = np.array([[156, 100], [244, 100], [200, 300]], np.int32)
        cv2.fillPoly(rgb, [shirt], (236, 236, 232), cv2.LINE_AA)
        cv2.ellipse(a, (200, 104), (22, 16), 0, 0, 360, 0.0, -1, cv2.LINE_AA)       # open collar: neck skin
        for sx in (-1, 1):
            c = lambda x: 200 + sx * x
            cv2.fillPoly(rgb, [np.array([[c(22), 96], [c(58), 100], [c(40), 160]], np.int32)], (225, 225, 220), cv2.LINE_AA)
            cv2.line(rgb, (c(44), 100), (c(2), 300), dark, 3, cv2.LINE_AA)
            cv2.line(rgb, (c(74), 105), (c(50), 200), dark, 2, cv2.LINE_AA)
            cv2.line(rgb, (c(122), 430), (c(62), 430), dark, 2, cv2.LINE_AA)
        cv2.line(rgb, (200, 300), (204, 640), dark, 2, cv2.LINE_AA)
        for y in (360, 440):
            cv2.circle(rgb, (206, y), 6, (200, 180, 120), -1, cv2.LINE_AA)
        return Outfit(key, spec["title"], Piece(rgb, a), _sleeve(fab), _sleeve(fab, 0.86, 0.76), 0.42,
                      main_fabric=spec["fabric"])
    if key == "agbada":
        shape = _torso_shape(flare=0.9, top_extra=26)
        rgb, a = _torso_piece(fab, shape, 0.8)
        _neck_hole(a)
        # embroidery: round neckline + big front panel
        cv2.ellipse(rgb, (200, 100), (62, 40), 0, 0, 180, gold, 5, cv2.LINE_AA)
        cv2.ellipse(rgb, (200, 100), (74, 50), 0, 0, 180, gold, 3, cv2.LINE_AA)
        panel = np.array([[150, 135], [250, 135], [236, 330], [200, 380], [164, 330]], np.int32)
        cv2.polylines(rgb, [panel], True, gold, 4, cv2.LINE_AA)
        for i in range(6):
            y = 160 + i * 32
            cv2.circle(rgb, (200, y), 7, gold, 2, cv2.LINE_AA)
            cv2.line(rgb, (176, y), (224, y), gold, 1, cv2.LINE_AA)
        # wide flowing sleeves
        upper = _sleeve(fab, 1.25, 1.9)
        lower = _sleeve(fab, 1.9, 2.3)
        return Outfit(key, spec["title"], Piece(rgb, a), upper, lower, 0.6, loose=True, main_fabric=spec["fabric"])
    if key == "senator":
        shape = _torso_shape()
        rgb, a = _torso_piece(fab, shape)
        _neck_hole(a)
        cv2.ellipse(rgb, (200, 100), (56, 34), 0, 0, 180, gold, 3, cv2.LINE_AA)   # collar trim
        cv2.line(rgb, (200, 134), (200, 330), gold, 3, cv2.LINE_AA)                # placket trim
        for y in range(150, 330, 30):
            cv2.line(rgb, (186, y), (214, y + 12), gold, 2, cv2.LINE_AA)
            cv2.line(rgb, (214, y), (186, y + 12), gold, 2, cv2.LINE_AA)
        for sx in (-1, 1):
            cv2.line(rgb, (200 + sx * 70, 140), (200 + sx * 70, 330), gold, 2, cv2.LINE_AA)
        return Outfit(key, spec["title"], Piece(rgb, a), _sleeve(fab), _sleeve(fab, 0.86, 0.74, cuff=None), 0.4,
                      main_fabric=spec["fabric"])
    if key == "ankara_shirt":
        shape = _torso_shape()
        rgb, a = _torso_piece(fab, shape, 0.55)
        _neck_hole(a)
        for sx in (-1, 1):                                                        # collar
            cv2.fillPoly(rgb, [np.array([[200 + sx * 54, 90], [200 + sx * 6, 128], [200 + sx * 40, 150]], np.int32)],
                         (16, 120, 128), cv2.LINE_AA)
        cv2.line(rgb, (200, 128), (200, 640), (40, 40, 40), 2, cv2.LINE_AA)
        for y in range(170, 600, 70):
            cv2.circle(rgb, (208, y), 5, (245, 245, 240), -1, cv2.LINE_AA)
        return Outfit(key, spec["title"], Piece(rgb, a), _sleeve(fab), _sleeve(fab, 0.86, 0.76), 0.4,
                      main_fabric=spec["fabric"])
    if key == "hoodie":
        shape = _torso_shape(top_extra=8)
        rgb, a = _torso_piece(fab, shape, 0.6)
        _neck_hole(a)
        cv2.ellipse(rgb, (200, 104), (70, 46), 0, 0, 360, (118, 118, 122), 16, cv2.LINE_AA)   # hood ring
        for sx in (-1, 1):                                                                       # drawstrings
            cv2.line(rgb, (200 + sx * 20, 148), (200 + sx * 24, 260), (235, 235, 235), 4, cv2.LINE_AA)
        pocket = np.array([[120, 470], [280, 470], [300, 600], [100, 600]], np.int32)
        cv2.polylines(rgb, [pocket], True, (110, 110, 114), 3, cv2.LINE_AA)
        return Outfit(key, spec["title"], Piece(rgb, a), _sleeve(fab, 1.05, 0.9), _sleeve(fab, 0.9, 0.8,
                      cuff=(120, 120, 124)), 0.46, main_fabric=spec["fabric"])
    if key == "denim_jacket":
        shape = _torso_shape()
        rgb, a = _torso_piece(fab, shape, 0.6)
        tee = np.array([[160, 100], [240, 100], [236, 640], [164, 640]], np.int32)
        cv2.fillPoly(rgb, [tee], (236, 236, 232), cv2.LINE_AA)
        _neck_hole(a)
        stitch = (205, 150, 70)
        for sx in (-1, 1):
            c = lambda x: 200 + sx * x
            cv2.fillPoly(rgb, [np.array([[c(56), 92], [c(30), 112], [c(58), 170], [c(96), 116]], np.int32)],
                         (48, 76, 116), cv2.LINE_AA)
            cv2.rectangle(rgb, (min(c(60), c(120)), 230), (max(c(60), c(120)), 300), (50, 78, 120), -1)
            cv2.rectangle(rgb, (min(c(60), c(120)), 230), (max(c(60), c(120)), 300), stitch, 2)
            cv2.line(rgb, (c(40), 100), (c(40), 640), stitch, 2, cv2.LINE_AA)
            for y in (200, 330, 460):
                cv2.circle(rgb, (c(48), y), 6, (190, 160, 90), -1, cv2.LINE_AA)
        return Outfit(key, spec["title"], Piece(rgb, a), _sleeve(fab), _sleeve(fab, 0.86, 0.76, cuff=(48, 76, 116)),
                      0.44, main_fabric=spec["fabric"])
    raise KeyError(key)


OUTFITS: Dict[str, dict] = {
    "suit": {"title": "Business suit and tie", "fabric": "charcoal_wool"},
    "blazer": {"title": "Navy blazer, open shirt", "fabric": "navy_wool"},
    "agbada": {"title": "Agbada", "fabric": "cream_brocade"},
    "senator": {"title": "Senator kaftan", "fabric": "black_cloth"},
    "ankara_shirt": {"title": "Ankara shirt", "fabric": "ankara"},
    "hoodie": {"title": "Hoodie", "fabric": "heather_grey"},
    "denim_jacket": {"title": "Denim jacket", "fabric": "denim"},
}


def outfit_preview(key: str, fabric_override: Optional[np.ndarray] = None, w: int = 160) -> np.ndarray:
    """Small picture of an outfit (for the picker)."""
    o = build_outfit(key, fabric_override)
    bg = np.full((CH, CW, 3), 245, np.uint8)
    a = o.torso.alpha[..., None]
    img = (o.torso.rgb * a + bg * (1 - a)).astype(np.uint8)
    for sx, base in ((-1, C_SL), (1, C_SR)):
        sl = o.upper
        m = cv2.getAffineTransform(np.float32([[0, 0], [SLEEVE_W, 0], [0, SLEEVE_H]]),
                                   np.float32(_seg_quad(np.array(base), np.array(base) + (sx * 60, 260), 200 * o.sleeve_width)[:3]))
        r = cv2.warpAffine(sl.rgb, m, (CW, CH))
        al = cv2.warpAffine(sl.alpha, m, (CW, CH))[..., None]
        img = (r * al + img * (1 - al)).astype(np.uint8)
    return cv2.resize(img, (w, int(CH * w / CW)), interpolation=cv2.INTER_AREA)


def _seg_quad(p0: np.ndarray, p1: np.ndarray, width: float) -> np.ndarray:
    """Corners (top-left, top-right, bottom-left, bottom-right) of a strip from p0 to p1."""
    d = p1 - p0
    n = np.linalg.norm(d) + 1e-6
    perp = np.array([-d[1], d[0]]) / n * width / 2
    return np.array([p0 - perp, p0 + perp, p1 - perp, p1 + perp], np.float32)


# ---------- skin ----------
def skin_sample_ycc(rgb: np.ndarray, face_lm: np.ndarray) -> Optional[np.ndarray]:
    """Cheek pixels (YCrCb) of the REAL face, from the face tracker's 478 points."""
    pts = []
    h, w = rgb.shape[:2]
    for a, b in ((50, 205), (280, 425), (101, 118), (330, 347)):
        p = (face_lm[a, :2] + face_lm[b, :2]) / 2
        x, y = int(p[0]), int(p[1])
        r = max(3, int(np.linalg.norm(face_lm[33, :2] - face_lm[263, :2]) * 0.06))
        if r <= x < w - r and r <= y < h - r:
            pts.append(rgb[y - r:y + r, x - r:x + r].reshape(-1, 3))
    if not pts:
        return None
    px = np.concatenate(pts).reshape(-1, 1, 3).astype(np.uint8)
    return cv2.cvtColor(px, cv2.COLOR_RGB2YCrCb).reshape(-1, 3).astype(np.float32)


@dataclass
class SkinModel:
    mean: np.ndarray            # CrCb mean
    icov: np.ndarray            # inverse covariance (CrCb)
    y_lo: float
    y_hi: float

    @classmethod
    def from_samples(cls, ycc: np.ndarray) -> "SkinModel":
        cc = ycc[:, 1:]
        mean = cc.mean(0)
        cov = np.cov(cc.T) + np.eye(2) * 9.0        # widen a little: hands/arms are lit differently
        y = ycc[:, 0]
        return cls(mean, np.linalg.inv(cov), float(np.percentile(y, 2) * 0.45), 255.0)

    def table(self) -> np.ndarray:
        """256x256 lookup (Cr, Cb) -> skin probability; rebuilt only when the model changes."""
        key = (tuple(np.round(self.mean, 2)), tuple(np.round(self.icov.ravel(), 5)))
        if getattr(self, "_key", None) != key:
            cr, cb = np.mgrid[0:256, 0:256].astype(np.float32)
            d0, d1 = cr - self.mean[0], cb - self.mean[1]
            ic = self.icov
            m = ic[0, 0] * d0 * d0 + (ic[0, 1] + ic[1, 0]) * d0 * d1 + ic[1, 1] * d1 * d1
            self._lut = np.clip((12.0 - m) / 8.0, 0, 1).astype(np.float32)   # ~ within 3.5 sigma -> skin
            self._key = key
        return self._lut

    def prob(self, ycc: np.ndarray) -> np.ndarray:
        y = ycc.astype(np.uint8) if ycc.dtype != np.uint8 else ycc
        p = self.table()[y[..., 1], y[..., 2]]
        p = np.where(y[..., 0] < self.y_lo, 0.0, p)
        return p.astype(np.float32)


# ---------- the styler ----------
class BodyStyler:
    """Applies skin match + outfit to Face Swap pictures. Safe to call from the pipeline thread."""

    def __init__(self, outfit: Optional[str] = None, skin_match: bool = True,
                 fabric_image: Optional[np.ndarray] = None, work_width: int = 640):
        import mediapipe as mp
        self.pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=1, smooth_landmarks=True,
                                           enable_segmentation=True, smooth_segmentation=True,
                                           min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.skin_match = skin_match
        self.work_width = work_width
        self.outfit: Optional[Outfit] = None
        if outfit:
            fab = None
            if fabric_image is not None:
                fab = cv2.resize(fabric_image, (256, int(256 * fabric_image.shape[0] / fabric_image.shape[1])),
                                 interpolation=cv2.INTER_AREA)
            self._fab_override = fab
            self.outfit = build_outfit(outfit, fab)
        self.skin: Optional[SkinModel] = None
        self._target_lab: Optional[np.ndarray] = None
        self._pts: Optional[np.ndarray] = None
        self._lock = threading.Lock()
        self.last_ms = 0.0
        self.found = False

    def close(self) -> None:
        try:
            self.pose.close()
        except Exception:
            pass

    def learn_real_skin(self, rgb: np.ndarray, face_lm: np.ndarray) -> None:
        """Call with the camera picture (real face) now and then."""
        if face_lm is None:
            return
        s = skin_sample_ycc(rgb, face_lm)
        if s is not None and len(s) > 50:
            m = SkinModel.from_samples(s)
            if self.skin is None:
                self.skin = m
            else:   # smooth over time
                self.skin.mean = 0.9 * self.skin.mean + 0.1 * m.mean
                self.skin.icov = 0.9 * self.skin.icov + 0.1 * m.icov
                self.skin.y_lo = 0.9 * self.skin.y_lo + 0.1 * m.y_lo

    # ----- per picture -----
    def process(self, rgb: np.ndarray, face_lm: Optional[np.ndarray] = None) -> np.ndarray:
        """rgb: the Face Swap picture. face_lm: the face tracker's points for this picture (optional,
        gives an exact face outline so the outfit reaches right up to the jaw)."""
        import time
        t0 = time.perf_counter()
        h0, w0 = rgb.shape[:2]
        k = min(1.0, self.work_width / w0)
        img = cv2.resize(rgb, (int(w0 * k), int(h0 * k)), interpolation=cv2.INTER_AREA) if k < 1 else rgb
        res = self.pose.process(img)
        if res.pose_landmarks is None:
            self.found = False
            self.last_ms = (time.perf_counter() - t0) * 1000
            return rgb
        self.found = True
        h, w = img.shape[:2]
        lm = np.array([[p.x * w, p.y * h, p.visibility] for p in res.pose_landmarks.landmark], np.float32)
        pts = lm[:, :2]
        if self._pts is not None and len(self._pts) == len(pts):
            pts = 0.5 * self._pts + 0.5 * pts                  # steady, little lag
        self._pts = pts
        vis = lm[:, 2]
        person = res.segmentation_mask.astype(np.float32) if res.segmentation_mask is not None else np.ones((h, w), np.float32)
        out = img.copy()
        ycc = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)
        skinp = self.skin.prob(ycc) * person if self.skin is not None else np.zeros((h, w), np.float32)
        head = self._head_mask(pts, h, w)
        self._exact = face_lm is not None and len(face_lm) >= 468
        if face_lm is not None and len(face_lm) >= 468:
            head = self._exact_head(face_lm[:, :2] * k, pts, h, w)
        self._cover = None
        if self.outfit is not None:
            out = self._dress(out, img, pts, vis, person, skinp, head)
        if self.skin_match and self.skin is not None:
            bare = skinp * (1 - head)
            if self._cover is not None:
                bare = bare * (1 - self._cover)                 # skin under the new outfit is gone
            out = self._match_skin(out, pts, bare)
        if k < 1:
            out = cv2.resize(out, (w0, h0), interpolation=cv2.INTER_LINEAR)
            # keep the full-resolution face (Face Swap's detail) where nothing was changed
            out = np.where(self._full_head(pts, k, h0, w0)[..., None] > 0, rgb, out)
        self.last_ms = (time.perf_counter() - t0) * 1000
        return out

    @staticmethod
    def _exact_head(flm: np.ndarray, pts: np.ndarray, h: int, w: int) -> np.ndarray:
        """Face outline (exact) + hair (above the eyebrows); the sides of the jaw and neck are free."""
        m = np.zeros((h, w), np.float32)
        oval = flm[FACE_OVAL]
        c = oval.mean(0)
        oval = c + (oval - c) * 1.04
        cv2.fillPoly(m, [oval.astype(np.int32)], 1.0, cv2.LINE_AA)
        brow = (flm[105] + flm[334]) / 2
        chin = flm[152]
        up = brow - chin
        L = np.linalg.norm(up) + 1e-6
        up /= L
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        above = ((xx - brow[0]) * up[0] + (yy - brow[1]) * up[1]) > -L * 0.05
        ell = BodyStyler._head_mask(pts, h, w) > 0.3
        hair = (above & ell).astype(np.float32)
        m = np.maximum(m, hair)
        return cv2.GaussianBlur(m, (0, 0), max(1.5, L * 0.03))

    def _full_head(self, pts, k, h0, w0):
        m = self._head_mask(pts / k, h0, w0)
        return (m > 0.5).astype(np.uint8)

    @staticmethod
    def _head_mask(pts: np.ndarray, h: int, w: int) -> np.ndarray:
        """Face + hair area (never touched by the outfit or the skin step)."""
        eyes = (pts[L_EYE] + pts[R_EYE]) / 2
        mouth = (pts[M_L] + pts[M_R]) / 2
        ear_w = np.linalg.norm(pts[L_EAR] - pts[R_EAR])
        down = mouth - eyes
        chin = mouth + down * 1.0
        top = eyes - down * 2.7                                   # top of the hair
        center = (top + chin) / 2
        ax_x = max(ear_w * 0.72, 8)
        ax_y = max(np.linalg.norm(chin - top) / 2, 8)
        ang = np.degrees(np.arctan2(down[0], down[1]))
        m = np.zeros((h, w), np.float32)
        cv2.ellipse(m, (int(center[0]), int(center[1])), (int(ax_x), int(ax_y)), -ang, 0, 360, 1.0, -1, cv2.LINE_AA)
        return cv2.GaussianBlur(m, (0, 0), max(2.0, ax_x * 0.08))

    def _face_skin_lab(self, img: np.ndarray, pts: np.ndarray) -> Optional[np.ndarray]:
        """Skin colour of the (swapped) face: cheeks between the eyes and the mouth corners."""
        h, w = img.shape[:2]
        eye_d = np.linalg.norm(pts[L_EYE] - pts[R_EYE])
        r = max(2, int(eye_d * 0.16))
        samples = []
        for e, m in ((L_EYE, M_L), (R_EYE, M_R)):
            p = pts[e] * 0.45 + pts[m] * 0.55
            x, y = int(p[0]), int(p[1])
            if r <= x < w - r and r <= y < h - r:
                samples.append(img[y - r:y + r, x - r:x + r].reshape(-1, 3))
        if not samples:
            return None
        px = np.concatenate(samples).reshape(-1, 1, 3)
        lab = cv2.cvtColor(px, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
        return np.median(lab, axis=0)

    def _match_skin(self, out: np.ndarray, pts: np.ndarray, skinp: np.ndarray) -> np.ndarray:
        tgt = self._face_skin_lab(out, pts)
        if tgt is None:
            return out
        self._target_lab = tgt if self._target_lab is None else 0.8 * self._target_lab + 0.2 * tgt
        sel = skinp > 0.5
        if sel.sum() < 30:
            return out
        ys, xs = np.where(skinp > 0.05)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        roi = out[y0:y1, x0:x1]
        lab = cv2.cvtColor(roi, cv2.COLOR_RGB2LAB).astype(np.float32)
        body = np.median(lab[sel[y0:y1, x0:x1]], axis=0)
        shift = self._target_lab - body
        shift[0] *= 0.5                                          # keep the room's light on the body
        a = cv2.GaussianBlur(skinp[y0:y1, x0:x1], (0, 0), 1.2)[..., None]
        lab = lab + a * shift
        out = out.copy()
        out[y0:y1, x0:x1] = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
        return out

    # ----- outfit -----
    def _dress(self, out, img, pts, vis, person, skinp, head) -> np.ndarray:
        o = self.outfit
        H_, W_ = img.shape[:2]
        sl, sr = pts[SH_L], pts[SH_R]
        # MediaPipe "left" is the person's left = image right; order by image x
        if sl[0] > sr[0]:
            sl, sr = sr, sl
            el, er, wl, wr, hl, hr = pts[EL_R], pts[EL_L], pts[WR_R], pts[WR_L], pts[HIP_R], pts[HIP_L]
            vel, ver, vwl, vwr = vis[EL_R], vis[EL_L], vis[WR_R], vis[WR_L]
            hand_l, hand_r = HAND_R, HAND_L
        else:
            el, er, wl, wr, hl, hr = pts[EL_L], pts[EL_R], pts[WR_L], pts[WR_R], pts[HIP_L], pts[HIP_R]
            vel, ver, vwl, vwr = vis[EL_L], vis[EL_R], vis[WR_L], vis[WR_R]
            hand_l, hand_r = HAND_L, HAND_R
        vhip = min(vis[HIP_L], vis[HIP_R])
        sw = float(np.linalg.norm(sr - sl))
        if sw < 12:
            return out
        across = (sr - sl) / sw
        down = np.array([-across[1], across[0]])
        if down[1] < 0:
            down = -down
        if vhip < 0.5:                                           # hips out of view (sitting, cropped)
            hl = sl + down * sw * 2.0 + across * sw * 0.06
            hr = sr + down * sw * 2.0 - across * sw * 0.06
        # work only in the box around the body (fast)
        ys, xs = np.where(person > 0.4)
        cand = [sl, sr, hl, hr, el, er, wl, wr]
        bx = np.array(cand, np.float32)
        x0 = int(min(bx[:, 0].min(), xs.min() if len(xs) else W_) - sw * 0.9)
        x1 = int(max(bx[:, 0].max(), xs.max() if len(xs) else 0) + sw * 0.9)
        y0 = int(min(bx[:, 1].min(), ys.min() if len(ys) else H_) - sw * 0.6)
        y1 = int(max(bx[:, 1].max(), ys.max() if len(ys) else 0) + sw * 0.6)
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W_, x1), min(H_, y1)
        if x1 - x0 < 16 or y1 - y0 < 16:
            return out
        off = np.array([x0, y0], np.float32)
        w, h = x1 - x0, y1 - y0
        sl, sr, hl, hr, el, er, wl, wr = [p - off for p in (sl, sr, hl, hr, el, er, wl, wr)]
        pts_r = pts - off
        img_r, person_r, skin_r, head_r = img[y0:y1, x0:x1], person[y0:y1, x0:x1], skinp[y0:y1, x0:x1], head[y0:y1, x0:x1]

        # body piece: canonical shoulders/hips -> picture
        Hm = cv2.getPerspectiveTransform(np.float32([C_SL, C_SR, C_HL, C_HR]), np.float32([sl, sr, hl, hr]))
        rgb_new = cv2.warpPerspective(o.torso.rgb, Hm, (w, h), flags=cv2.INTER_LINEAR).astype(np.float32)
        alpha = cv2.warpPerspective(o.torso.alpha, Hm, (w, h), flags=cv2.INTER_LINEAR)
        # sleeves (over the body: arms are in front for a camera facing you)
        sleeve_w = sw * o.sleeve_width
        src3 = np.float32([[0, 0], [SLEEVE_W, 0], [0, SLEEVE_H]])
        for s, e, wr_, ve, vw in ((sl, el, wl, vel, vwl), (sr, er, wr, ver, vwr)):
            if ve < 0.3:
                continue
            parts = [(o.upper, _seg_quad(s + (e - s) * -0.08, e, sleeve_w))]
            if o.lower is not None and vw >= 0.3:
                parts.append((o.lower, _seg_quad(e - (e - s) * 0.05, e + (wr_ - e) * 0.92, sleeve_w * 0.95)))
            # elbow joint: round patch so the two sleeve parts join smoothly
            joint = np.zeros((h, w), np.float32)
            cv2.circle(joint, (int(e[0]), int(e[1])), int(sleeve_w * 0.45), 1.0, -1, cv2.LINE_AA)
            jc = tile_to(self._fill_tex(), h, w).astype(np.float32) * 0.94
            rgb_new = jc * joint[..., None] + rgb_new * (1 - joint[..., None])
            alpha = joint + alpha * (1 - joint)
            for piece, q in parts:
                m = cv2.getAffineTransform(src3, q[:3])
                r = cv2.warpAffine(piece.rgb, m, (w, h)).astype(np.float32)
                a = cv2.warpAffine(piece.alpha, m, (w, h))
                rgb_new = r * a[..., None] + rgb_new * (1 - a[..., None])
                alpha = a + alpha * (1 - a)
        # fit the body (unless it's a loose outfit like agbada)
        if not o.loose:
            body = cv2.dilate((person_r > 0.4).astype(np.uint8), np.ones((3, 3), np.uint8),
                              iterations=max(1, int(sw * 0.05)))
            alpha *= cv2.GaussianBlur(body.astype(np.float32), (0, 0), 1.5)
        # old clothes that the new outfit doesn't cover (upper body only): cover them with fabric
        clothes = np.clip(person_r - skin_r, 0, 1) * (1 - head_r)
        clothes_all = np.clip(person_r - skin_r, 0, 1)
        y_hip = max(hl[1], hr[1]) + sw * 0.15
        upper_zone = np.clip((y_hip - np.arange(h, dtype=np.float32)[:, None]) / (sw * 0.2) + 1, 0, 1)
        # clothes are never above the neck (hair, dreads and hats stay)
        mid = (sl + sr) / 2
        yy0, xx0 = np.mgrid[0:h, 0:w].astype(np.float32)
        proj = (xx0 - mid[0]) * down[0] + (yy0 - mid[1]) * down[1]
        neck_ok = proj > -sw * 0.3
        # a bit higher up (raised shoulders), cover only pixels that look like the old shirt
        chest = (proj > sw * 0.1) & (proj < sw * 0.9) & (clothes_all > 0.6)
        if chest.sum() > 50:
            lab_r = cv2.cvtColor(img_r, cv2.COLOR_RGB2LAB).astype(np.float32)
            ref = np.median(lab_r[chest], axis=0)
            spread = np.percentile(np.abs(lab_r[chest] - ref).sum(1), 80) + 8
            like_shirt = np.abs(lab_r - ref).sum(2) < spread
            neck_ok = neck_ok | (like_shirt & (proj > -sw * 0.75))
        extra = (clothes_all > 0.5) * upper_zone * (alpha < 0.5) * neck_ok
        if extra.any():
            ex = cv2.GaussianBlur(extra.astype(np.float32), (0, 0), 1.5)
            fill = tile_to(self._fill_tex(), h, w).astype(np.float32)
            rgb_new = fill * ex[..., None] + rgb_new * (1 - ex[..., None])
            alpha = np.maximum(alpha, ex)
        # never over the face/hair
        eyes = (pts_r[L_EYE] + pts_r[R_EYE]) / 2
        mouth = (pts_r[M_L] + pts_r[M_R]) / 2
        dvec = mouth - eyes
        dn = dvec / (np.linalg.norm(dvec) + 1e-6)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        chin = mouth + dvec * 0.8                     # just above the chin: the chin itself stays face
        below = np.clip(((xx - chin[0]) * dn[0] + (yy - chin[1]) * dn[1]) / (np.linalg.norm(dvec) * 0.3 + 1), 0, 1)
        protect = head_r if self._exact else head_r * (1 - below * (1 - np.clip(skin_r * 1.5, 0, 1)))
        alpha *= (1 - protect)
        # hands stay on top: past the wrist, keep what looks like this hand's own skin
        ycc_r = cv2.cvtColor(img_r, cv2.COLOR_RGB2YCrCb)
        for ids, (s_, e_, w_) in ((hand_l, (sl, el, wl)), (hand_r, (sr, er, wr))):
            hp = pts_r[list(ids)]
            inside = ((hp[:, 0] >= 0) & (hp[:, 0] < w) & (hp[:, 1] >= 0) & (hp[:, 1] < h)).mean()
            if vis[ids[0]] < 0.5 or inside < 0.75:        # hand not in the picture
                continue
            c = hp[1:].mean(0) * 0.7 + hp[0] * 0.3
            fwd = w_ - e_
            fwd = fwd / (np.linalg.norm(fwd) + 1e-6)
            rad = max(np.linalg.norm(hp - c, axis=1).max() * 1.8, sw * 0.18)
            zone = np.zeros((h, w), np.float32)
            cv2.circle(zone, (int(c[0]), int(c[1])), int(rad), 1.0, -1, cv2.LINE_AA)
            past = ((xx - w_[0]) * fwd[0] + (yy - w_[1]) * fwd[1]) > -sw * 0.04
            zone *= past
            # this hand's skin colour, learned from the hand itself
            r_ = max(2, int(sw * 0.03))
            samp = []
            for p_ in list(hp[1:]) + [c]:
                x_, y_ = int(p_[0]), int(p_[1])
                if r_ <= x_ < w - r_ and r_ <= y_ < h - r_:
                    samp.append(ycc_r[y_ - r_:y_ + r_, x_ - r_:x_ + r_].reshape(-1, 3).astype(np.float32))
            hs = skin_r.copy()
            if samp:
                loc = SkinModel.from_samples(np.concatenate(samp))
                hs = np.maximum(hs, loc.prob(ycc_r))
            kk = max(3, int(sw * 0.06)) | 1
            hs = cv2.morphologyEx((hs > 0.3).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((kk, kk), np.uint8))
            hs = cv2.GaussianBlur(hs.astype(np.float32), (0, 0), 1.0)
            alpha *= 1 - zone * hs
        alpha = cv2.GaussianBlur(alpha, (0, 0), max(0.8, sw * 0.025) if o.loose else 0.8)   # soft, natural edges
        # lighting from the real clothes: folds and shadows carry over
        L = cv2.cvtColor(img_r, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
        cm = (clothes > 0.5).astype(np.float32)
        q = 4                                                    # big blur at quarter size
        sm = (max(1, w // q), max(1, h // q))
        big = max(2.0, sw * 0.35 / q)
        num = cv2.GaussianBlur(cv2.resize(L * cm, sm, interpolation=cv2.INTER_AREA), (0, 0), big)
        den = cv2.GaussianBlur(cv2.resize(cm, sm, interpolation=cv2.INTER_AREA), (0, 0), big) + 1e-3
        L_s = cv2.resize(num / den, (w, h), interpolation=cv2.INTER_LINEAR)
        local = np.where(cm > 0, L / np.maximum(L_s, 1), 1.0).astype(np.float32)
        # folds and creases only (not logos, prints or stains of the old clothes)
        local = cv2.GaussianBlur(np.clip(local, 0.75, 1.2), (0, 0), max(1.4, sw * 0.012))
        local = 1.0 + (local - 1.0) * 0.6
        n = cm.sum()
        mean_L = float((L * cm).sum() / n) if n > 50 else 128.0
        light = np.clip(L_s / max(mean_L, 1), 0.7, 1.25) * np.clip(mean_L / 150.0, 0.75, 1.15)
        shade = np.clip(local ** 0.8 * light, 0.45, 1.35)
        rgb_new *= shade[..., None]
        self._cover = np.zeros((H_, W_), np.float32)
        self._cover[y0:y1, x0:x1] = alpha
        a = alpha[..., None]
        roi = out[y0:y1, x0:x1].astype(np.float32)
        out = out.copy()
        out[y0:y1, x0:x1] = np.clip(rgb_new * a + roi * (1 - a), 0, 255).astype(np.uint8)
        return out

    def _fill_tex(self) -> np.ndarray:
        if getattr(self, "_fill", None) is None:
            o = self.outfit
            self._fill = (self._fab_override if getattr(self, "_fab_override", None) is not None
                          else fabric(o.main_fabric) if o.main_fabric else o.torso.rgb[300:556, 136:264])
            self._fill = cv2.resize(self._fill, (int(self._fill.shape[1] * 0.6), int(self._fill.shape[0] * 0.6)),
                                    interpolation=cv2.INTER_AREA)
        return self._fill


class BodyWorker:
    """Runs the BodyStyler in its own thread so the call stays smooth: always works on the newest
    Face Swap picture, never queues old ones."""

    def __init__(self, factory):
        self._factory = factory
        self._cond = threading.Condition()
        self._job = None
        self._out: Optional[np.ndarray] = None
        self._stop = False
        self.error: Optional[str] = None
        self.ms = 0.0
        self.done = 0
        self._t = threading.Thread(target=self._run, daemon=True, name="body-style")
        self._t.start()

    def submit(self, frame: np.ndarray, face_lm: Optional[np.ndarray], cam_rgb: Optional[np.ndarray] = None,
               cam_lm: Optional[np.ndarray] = None, learn: bool = False) -> None:
        with self._cond:
            prev = self._job
            self._job = (frame, face_lm, cam_rgb, cam_lm, learn or (prev is not None and prev[4]))
            self._cond.notify()

    def result(self) -> Optional[np.ndarray]:
        return self._out

    def close(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify()
        self._t.join(timeout=3)

    def _run(self) -> None:
        try:
            styler = self._factory()
        except Exception as e:          # never break the call over the outfit
            self.error = f"Outfit/skin could not start: {e}"
            return
        try:
            while True:
                with self._cond:
                    while self._job is None and not self._stop:
                        self._cond.wait(0.5)
                    if self._stop:
                        return
                    frame, flm, cam, clm, learn = self._job
                    self._job = None
                try:
                    if learn and cam is not None and clm is not None:
                        styler.learn_real_skin(cam, clm)
                    self._out = styler.process(frame, flm)
                    self.ms = styler.last_ms
                    self.done += 1
                except Exception as e:
                    self.error = f"Outfit/skin step failed: {e}"
                    self._out = frame
        finally:
            styler.close()
