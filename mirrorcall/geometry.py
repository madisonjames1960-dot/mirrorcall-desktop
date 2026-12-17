"""Small geometry helpers (pure NumPy / OpenCV)."""
from __future__ import annotations

import math
from typing import Tuple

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
