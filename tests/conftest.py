import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["MIRRORCALL_HOME"] = tempfile.mkdtemp(prefix="mirrorcall_test_")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mirrorcall.benchmark import sample_face  # noqa: E402
from mirrorcall import tracking  # noqa: E402


@pytest.fixture(scope="session")
def face():
    img = sample_face()
    lm = tracking.detect_once(img)
    assert lm is not None
    return img, lm


@pytest.fixture(scope="session")
def rotate():
    def _rot(img, deg, dx=0, dy=0):
        h, w = img.shape[:2]
        m = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
        m[:, 2] += (dx, dy)
        return cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return _rot


@pytest.fixture(scope="session")
def turn_face():
    """Synthesise a head turn (degrees) of the sample face by rotating its 3D landmarks."""
    import math
    from mirrorcall.geometry import MeshWarper, border_points, delaunay
    img = sample_face()
    lm = tracking.detect_once(img)
    h, w = img.shape[:2]
    p = lm[tracking.MESH_POINTS].astype(np.float64)
    c = p[:, :3].mean(0)
    b = border_points(w, h, 4)
    src = np.vstack([p[:, :2].astype(np.float32), b])
    mw = MeshWarper(src, delaunay(src), (w, h), map_scale=1.0)
    cache = {}

    def make(deg):
        if deg not in cache:
            a = math.radians(deg)
            x = c[0] + (p[:, 0] - c[0]) * math.cos(a) + (p[:, 2] - c[2]) * math.sin(a)
            dst = np.vstack([np.stack([x, p[:, 1]], 1).astype(np.float32), b])
            out = mw.warp(img, dst)
            cache[deg] = (out, tracking.detect_once(out))
        return cache[deg]
    return make
