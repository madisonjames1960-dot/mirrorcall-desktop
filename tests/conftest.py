import os
import sys
import tempfile
from pathlib import Path

import cv2
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["MIRRORCALL_HOME"] = tempfile.mkdtemp(prefix="mirrorcall_test_")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mirrorcall.samples import sample_face  # noqa: E402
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
