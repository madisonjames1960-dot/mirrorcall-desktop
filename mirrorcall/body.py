"""Skin match for Face Swap: neck, arms and hands take the chosen face's skin colour, live.

How it works (every picture, on the normal processor):
1. MediaPipe Pose finds the person (outline, face, hands) - your real body, whatever you do.
2. Pixels on the person with your real skin colour (learned from your real face) are recoloured to
   the swapped face's skin colour. Your clothes, room and movements stay exactly as filmed.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

# face outline from the face tracker's 478 points (jaw, cheeks, forehead)
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
             148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]

# eyes and inner lips (never recoloured)
EYE_L = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
EYE_R = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
LIPS_IN = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]

# pose landmark ids (MediaPipe)
NOSE, L_EYE, R_EYE, L_EAR, R_EAR, M_L, M_R = 0, 2, 5, 7, 8, 9, 10
SH_L, SH_R, EL_L, EL_R, WR_L, WR_R = 11, 12, 13, 14, 15, 16
HAND_L, HAND_R = (15, 17, 19, 21), (16, 18, 20, 22)
HIP_L, HIP_R = 23, 24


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
        cov = np.cov(cc.T) + np.eye(2) * 6.0        # widen a little: hands/arms are lit differently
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
    """Matches neck, arms and hands to the Face Swap face. Safe to call from the pipeline thread."""

    def __init__(self, skin_match: bool = True, work_width: int = 640, reference=None):
        """reference: (photo rgb, face points). The swapped face AND the neck, arms and hands take the
        reference photo's skin tone, adjusted to the light in your room. (The swap model itself keeps
        most of your own skin tone, so this step is what makes the complexion match the photo.)"""
        import mediapipe as mp
        self.pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=1, smooth_landmarks=True,
                                           enable_segmentation=True, smooth_segmentation=True,
                                           min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.skin_match = skin_match
        self.work_width = work_width
        self.skin: Optional[SkinModel] = None
        self._target_lab: Optional[np.ndarray] = None
        self.ref_lab: Optional[np.ndarray] = None
        self.ref_scene_L = 128.0
        if reference is not None and reference[1] is not None:
            rimg = np.ascontiguousarray(reference[0])
            self.ref_lab = self._face_cheeks_lab(rimg, np.asarray(reference[1])[:, :2])
            self.ref_scene_L = float(cv2.cvtColor(rimg, cv2.COLOR_RGB2LAB)[..., 0].mean())
        self.face_strength = 1.0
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
        gives an exact face outline and the swapped face's exact cheeks)."""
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
        person = res.segmentation_mask.astype(np.float32) if res.segmentation_mask is not None else np.ones((h, w), np.float32)
        ycc = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)
        skinp = self.skin.prob(ycc) * person if self.skin is not None else np.zeros((h, w), np.float32)
        head = self._head_mask(pts, h, w)
        self._exact = face_lm is not None and len(face_lm) >= 468
        if face_lm is not None and len(face_lm) >= 468:
            head = self._exact_head(face_lm[:, :2] * k, pts, h, w)
        if self.skin_match and self.skin is not None:
            flm = face_lm[:, :2] * k if self._exact else None
            zones = self._skin_zones(pts, lm[:, 2], h, w)          # neck, arms, hands - never the clothes' body
            plans = self._skin_plan(img, pts, skinp * (1 - head) * zones, flm)
            for mask, shift in plans:
                if k < 1:      # apply on the full-size picture: only skin pixels change, nothing gets softer
                    mask = cv2.resize(mask, (w0, h0), interpolation=cv2.INTER_LINEAR)
                rgb = apply_shift(rgb, mask, shift)
        self.last_ms = (time.perf_counter() - t0) * 1000
        return rgb

    @staticmethod
    def _skin_zones(pts: np.ndarray, vis: np.ndarray, h: int, w: int) -> np.ndarray:
        """Where bare skin can be: neck (chin to shoulders), both arms and both hands."""
        z = np.zeros((h, w), np.float32)
        sl, sr = pts[SH_L], pts[SH_R]
        sw = float(np.linalg.norm(sr - sl)) + 1e-6
        eyes = (pts[L_EYE] + pts[R_EYE]) / 2
        mouth = (pts[M_L] + pts[M_R]) / 2
        chin = mouth + (mouth - eyes) * 1.0
        mid = (sl + sr) / 2
        # neck: from the chin down to just below the shoulder line
        neck_bot = mid + (mid - chin) * 0.25
        cv2.line(z, tuple(int(v) for v in chin), tuple(int(v) for v in neck_bot), 1.0,
                 max(2, int(sw * 0.42)), cv2.LINE_AA)
        r = max(2, int(sw * 0.17))
        for s_, e_, w_, hand in ((SH_L, EL_L, WR_L, HAND_L), (SH_R, EL_R, WR_R, HAND_R)):
            if vis[e_] > 0.3:
                cv2.line(z, tuple(int(v) for v in pts[s_]), tuple(int(v) for v in pts[e_]), 1.0, 2 * r, cv2.LINE_AA)
            if vis[w_] > 0.3:
                cv2.line(z, tuple(int(v) for v in pts[e_]), tuple(int(v) for v in pts[w_]), 1.0, 2 * r, cv2.LINE_AA)
                hp = pts[list(hand)]
                c = hp.mean(0)
                rad = int(max(np.linalg.norm(hp - c, axis=1).max() * 1.8, sw * 0.2))
                cv2.circle(z, (int(c[0]), int(c[1])), rad, 1.0, -1, cv2.LINE_AA)
        return cv2.GaussianBlur(z, (0, 0), max(1.5, sw * 0.03))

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

    @staticmethod
    def _head_mask(pts: np.ndarray, h: int, w: int) -> np.ndarray:
        """Face + hair area (never touched by the skin step)."""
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

    @staticmethod
    def _face_cheeks_lab(img: np.ndarray, flm: np.ndarray) -> Optional[np.ndarray]:
        """Skin colour of the (swapped) face from the face tracker's exact cheek points."""
        s = skin_sample_ycc(img, flm)
        if s is None or len(s) < 30:
            return None
        ycc = s.reshape(-1, 1, 3).astype(np.uint8)
        rgb = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
        return np.median(lab, axis=0)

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

    def _target(self, img: np.ndarray, face_now: np.ndarray) -> np.ndarray:
        """The skin colour to aim for: the reference photo's complexion, in this room's light."""
        if self.ref_lab is None:
            return face_now                                  # no reference: match the swapped face
        scene_L = float(cv2.cvtColor(img, cv2.COLOR_RGB2LAB)[..., 0].mean())
        light = float(np.clip(scene_L / max(self.ref_scene_L, 1.0), 0.6, 1.25))
        L = float(np.clip(self.ref_lab[0] * light, 25, 235))
        ab = 0.6 * self.ref_lab[1:] + 0.4 * face_now[1:]     # the photo's tone, with this camera's colour cast
        return np.array([L, ab[0], ab[1]], np.float32)

    def _skin_plan(self, img: np.ndarray, pts: np.ndarray, skinp: np.ndarray,
                   flm: Optional[np.ndarray] = None):
        """[(soft mask, LAB shift), ...] for the face skin and for the body skin."""
        face_now = self._face_cheeks_lab(img, flm) if flm is not None else None
        if face_now is None:
            face_now = self._face_skin_lab(img, pts)
        if face_now is None:
            return []
        tgt = self._target(img, face_now)
        self._target_lab = tgt if self._target_lab is None else 0.8 * self._target_lab + 0.2 * tgt
        lim = np.array([60, 20, 20], np.float32)
        plans = []
        # 1. the swapped face's skin (not eyes, teeth, brows, hair)
        if self.ref_lab is not None and flm is not None:
            fshift = np.clip(self._target_lab - face_now, -lim, lim) * self.face_strength
            fmask = self._face_skin_mask(img, flm)
            if fmask is not None:
                plans.append((fmask, fshift))
        # 2. neck, arms, hands
        sel = skinp > 0.5
        if sel.sum() >= 30:
            lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
            body = np.median(lab[sel].astype(np.float32), axis=0)
            shift = np.clip(self._target_lab - body, -lim, lim)
            if self.ref_lab is None:
                shift[0] *= 0.5                              # (old mode) keep the room's light on the body
            plans.append((cv2.GaussianBlur(skinp, (0, 0), 1.2), shift))
        return plans

    @staticmethod
    def _face_skin_mask(img: np.ndarray, flm: np.ndarray) -> Optional[np.ndarray]:
        """Skin inside the face outline, judged by the face's own cheek colour."""
        samp = skin_sample_ycc(img, flm)
        if samp is None or len(samp) < 30:
            return None
        h, w = img.shape[:2]
        oval = flm[FACE_OVAL]
        c = oval.mean(0)
        m = np.zeros((h, w), np.float32)
        cv2.fillPoly(m, [(c + (oval - c) * 0.98).astype(np.int32)], 1.0, cv2.LINE_AA)
        fw = float(np.linalg.norm(flm[234] - flm[454]))
        m = cv2.GaussianBlur(m, (0, 0), max(1.5, fw * 0.035))
        x0, y0 = np.floor(oval.min(0) - fw * 0.15).astype(int)
        x1, y1 = np.ceil(oval.max(0) + fw * 0.15).astype(int)
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        if x1 - x0 < 8 or y1 - y0 < 8:
            return None
        # eyes and the inside of the mouth always keep their colour
        keep = np.zeros((h, w), np.uint8)
        for ids in (EYE_L, EYE_R, LIPS_IN):
            pts_ = flm[ids]
            cc = pts_.mean(0)
            cv2.fillPoly(keep, [(cc + (pts_ - cc) * 1.35).astype(np.int32)], 1, cv2.LINE_AA)
        m *= 1.0 - cv2.GaussianBlur(keep.astype(np.float32), (0, 0), max(1.0, fw * 0.015))
        model = SkinModel.from_samples(samp)
        ycc = cv2.cvtColor(np.ascontiguousarray(img[y0:y1, x0:x1]), cv2.COLOR_RGB2YCrCb)
        p = np.zeros((h, w), np.float32)
        p[y0:y1, x0:x1] = cv2.GaussianBlur(model.prob(ycc), (0, 0), 1.0)
        return m * p


def apply_shift(rgb: np.ndarray, mask: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """Recolour where mask > 0 (only inside the mask's box, so it stays fast)."""
    ys, xs = np.where(mask > 0.03)
    if len(ys) == 0:
        return rgb
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    lab = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2LAB).astype(np.float32)
    lab += mask[y0:y1, x0:x1, None] * shift.astype(np.float32)
    out = rgb.copy()
    out[y0:y1, x0:x1] = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    return out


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
        except Exception as e:          # never break the call over the skin step
            self.error = f"Skin match could not start: {e}"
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
                    self.error = f"Skin match failed: {e}"
                    self._out = frame
        finally:
            styler.close()
