"""Small geometry helpers (pure NumPy / OpenCV)."""
from __future__ import annotations

import math
from typing import Optional, Tuple

import cv2
import numpy as np


def similarity(src: np.ndarray, dst: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Best rotation+uniform scale+translation mapping src->dst (Umeyama, no reflection).

    Returns (2x3 matrix, scale, angle_radians).
    """
    src = np.asarray(src, np.float64)
    dst = np.asarray(dst, np.float64)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s0, d0 = src - mu_s, dst - mu_d
    var_s = (s0 ** 2).sum() / len(src)
    cov = d0.T @ s0 / len(src)
    u, sig, vt = np.linalg.svd(cov)
    d = np.eye(2)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        d[1, 1] = -1
    r = u @ d @ vt
    scale = float(np.trace(np.diag(sig) @ d) / (var_s + 1e-12))
    t = mu_d - scale * r @ mu_s
    m = np.hstack([scale * r, t[:, None]])
    angle = math.atan2(r[1, 0], r[0, 0])
    return m.astype(np.float32), scale, angle


def similarity3d(src: np.ndarray, dst: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Best 3D rotation + uniform scale + shift mapping src->dst (Kabsch/Umeyama, no reflection).

    dst ~= scale * src @ R.T + (mu_d - scale * mu_s @ R.T). Returns (R 3x3, scale, mu_s, mu_d).
    Used to separate a real head turn/nod (rigid, 3D) from a change of expression.
    """
    src = np.asarray(src, np.float64)
    dst = np.asarray(dst, np.float64)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    a, b = src - mu_s, dst - mu_d
    u, sig, vt = np.linalg.svd(b.T @ a)
    d = np.eye(3)
    d[2, 2] = 1.0 if np.linalg.det(u @ vt) >= 0 else -1.0
    r = u @ d @ vt
    scale = float((sig * np.diag(d)).sum() / ((a ** 2).sum() + 1e-12))
    return r, scale, mu_s, mu_d


def apply_affine(m: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, np.float32)
    return pts @ m[:, :2].T + m[:, 2]


def invert_affine(m: np.ndarray) -> np.ndarray:
    return cv2.invertAffineTransform(m.astype(np.float64)).astype(np.float32)


def border_points(w: int, h: int, per_side: int = 4) -> np.ndarray:
    xs = np.linspace(0, w - 1, per_side + 1)
    ys = np.linspace(0, h - 1, per_side + 1)
    pts = set()
    for x in xs:
        pts.add((x, 0.0)); pts.add((x, h - 1.0))
    for y in ys:
        pts.add((0.0, y)); pts.add((w - 1.0, y))
    return np.array(sorted(pts), np.float32)


def delaunay(points: np.ndarray) -> np.ndarray:
    from scipy.spatial import Delaunay
    tri = Delaunay(points)
    return tri.simplices.astype(np.int32)


class MeshWarper:
    """Piecewise-affine image warp. Source mesh is fixed; destination mesh changes every frame.

    Uses a triangle-index map + one cv2.remap, computed at reduced resolution for speed.
    """

    def __init__(self, src_points: np.ndarray, triangles: np.ndarray, size: Tuple[int, int],
                 map_scale: float = 0.5):
        self.src = np.asarray(src_points, np.float32)
        self.tris = triangles
        self.w, self.h = size
        self.map_scale = map_scale
        self.mw, self.mh = max(8, int(self.w * map_scale)), max(8, int(self.h * map_scale))
        ys, xs = np.mgrid[0:self.mh, 0:self.mw].astype(np.float32)
        # pixel centres of the small map expressed in full-size coordinates
        self.gx = (xs + 0.5) / map_scale - 0.5
        self.gy = (ys + 0.5) / map_scale - 0.5
        self._idx = np.empty((self.mh, self.mw), np.int32)
        self._src_tris = self.src[self.tris]  # (n,3,2)

    def maps(self, dst_points: np.ndarray, depth: Optional[np.ndarray] = None):
        """depth (optional, one value per point, bigger = further away): triangles are drawn far-to-near,
        so when the head turns and part of the face goes behind another part, the nearer part wins
        (no smearing/tearing where triangles overlap)."""
        dst = np.asarray(dst_points, np.float32)
        dt = dst[self.tris]                       # (n,3,2) full-size coords
        n = len(dt)
        # affine dst->src per triangle: [x y 1] @ A = [sx sy]
        x = np.concatenate([dt, np.ones((n, 3, 1), np.float32)], axis=2)    # (n,3,3)
        a = np.linalg.pinv(x.astype(np.float64)) @ self._src_tris.astype(np.float64)  # (n,3,2)
        a = a.astype(np.float32)
        # rasterise triangle ids on the small grid
        self._idx.fill(n)                                  # n = "outside every triangle"
        small = np.round(dt * self.map_scale).astype(np.int32)
        order = range(n) if depth is None else np.argsort(-np.asarray(depth, np.float64)[self.tris].mean(1),
                                                         kind="stable")
        for i in order:
            tri = small[i]
            # paint the edges too, so rounding never leaves 1-pixel gaps between triangles
            cv2.polylines(self._idx, [tri], True, int(i), 1)
            cv2.fillConvexPoly(self._idx, tri, int(i))
        # per-pixel affine from small per-triangle tables (row n = identity, for pixels outside)
        coef = np.zeros((6, n + 1), np.float32)
        coef[:, :n] = a.transpose(2, 1, 0).reshape(6, n)  # (sx: ax, bx, cx), (sy: ay, by, cy)
        coef[[0, 4], n] = 1.0
        idx = self._idx
        c = [np.take(coef[k], idx) for k in range(6)]
        mx = c[0] * self.gx + c[1] * self.gy + c[2]
        my = c[3] * self.gx + c[4] * self.gy + c[5]
        if self.map_scale != 1.0:
            mx = cv2.resize(mx, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
            my = cv2.resize(my, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        return mx, my

    def warp(self, img: np.ndarray, dst_points: np.ndarray, depth: Optional[np.ndarray] = None) -> np.ndarray:
        mx, my = self.maps(dst_points, depth)
        return cv2.remap(img, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
