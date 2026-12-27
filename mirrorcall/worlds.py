"""Virtual Worlds: ready-made places to put behind you (beach, office and more), like on mirrorcall.site.

The pictures are free photos under the Unsplash License (https://unsplash.com/license), the same ones the
website uses. The Windows build copies them from mirrorcall.site into mirrorcall/assets/worlds (see
tools/fetch_worlds.py); a scene whose picture is missing is simply not offered.

Each scene is framed so a person sits in it naturally (same numbers as the website's worlds-fit.js):
  zoom  how far to crop into the scene photo (wide room photos look far away behind someone at a desk)
  fx    the part of the photo (left to right) kept in the middle of the frame
  eye   the eye line of the photo; the scene is moved up or down so this line meets the person's eyes
  spot  where the person settles, left to right, so they don't block the main part of the scene
  head  the highest the top of the head should be. Someone sitting very close to the camera is made a
        little smaller so they fit the scene (never bigger, so the picture stays sharp)
"""
from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Fit:
    zoom: float = 1.08
    fx: float = 0.5
    eye: float = 0.5
    spot: float = 0.5
    head: float = 0.15


FITS: Dict[str, Fit] = {
    "beach": Fit(1.30, 0.42, 0.60, 0.42, 0.17),
    "apartment": Fit(1.12, 0.55, 0.58, 0.50, 0.14),
    "office": Fit(1.22, 0.50, 0.45, 0.50, 0.15),
    "rooftop": Fit(1.12, 0.50, 0.46, 0.50, 0.15),
    "resort": Fit(1.08, 0.50, 0.49, 0.50, 0.16),
    "library": Fit(1.15, 0.60, 0.48, 0.52, 0.14),
    "cafe": Fit(1.22, 0.55, 0.48, 0.50, 0.14),
    "cabin": Fit(1.12, 0.55, 0.62, 0.50, 0.14),
}
DEFAULT_FIT = Fit()
TITLES = {"beach": "Beach", "apartment": "Luxury apartment", "office": "Office", "rooftop": "Rooftop",
          "resort": "Holiday resort", "library": "Library", "cafe": "Cafe", "cabin": "Forest cabin"}


def fit_for(key: str) -> Fit:
    return FITS.get(key, DEFAULT_FIT)


def worlds_dir() -> Path:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
    p = base / "mirrorcall" / "assets" / "worlds"
    return p if p.exists() else Path(__file__).resolve().parent / "assets" / "worlds"


@dataclass(frozen=True)
class Scene:
    key: str
    title: str
    path: Path
    thumb: Optional[Path]


def scenes(folder: Optional[Path] = None) -> List[Scene]:
    """The scenes whose pictures are here, in the website's order."""
    folder = folder or worlds_dir()
    try:
        listed = json.loads((folder / "worlds.json").read_text(encoding="utf-8")).get("scenes") or []
    except (OSError, ValueError, AttributeError):
        listed = [{"key": k, "title": t} for k, t in TITLES.items()]
    out = []
    for s in listed:
        key = str(s.get("key") or "") if isinstance(s, dict) else ""
        if not key or not key.replace("-", "").isalnum():
            continue
        big, small = folder / f"{key}.jpg", folder / f"{key}-small.jpg"
        if big.is_file():
            out.append(Scene(key, str(s.get("title") or TITLES.get(key, key))[:40], big,
                             small if small.is_file() else None))
    return out


def scene(key: str, folder: Optional[Path] = None) -> Optional[Scene]:
    for s in scenes(folder):
        if s.key == key:
            return s
    return None


# ---------- placement (ported from the website's bg.js, all numbers are shares of the frame) ----------
@dataclass
class Box:
    top: float
    bottom: float
    left: float
    right: float
    cx: float
    area: float


def person_box(mask: np.ndarray, thr: float = 0.5) -> Optional[Box]:
    """Where the person is in the frame, from the outline (mask 0..1). None when nobody is found."""
    mh, mw = mask.shape[:2]
    on = mask >= thr
    n = int(on.sum())
    if n < mw * mh * 0.015:
        return None
    rows, cols = on.sum(axis=1), on.sum(axis=0)
    min_r, min_c = max(2, round(mw * 0.01)), max(2, round(mh * 0.01))
    r_ok, c_ok = np.nonzero(rows >= min_r)[0], np.nonzero(cols >= min_c)[0]
    if not len(r_ok) or not len(c_ok):
        return None
    top, bottom, left, right = int(r_ok[0]), int(r_ok[-1]), int(c_ok[0]), int(c_ok[-1])
    if top >= bottom or left >= right:
        return None
    xs = np.nonzero(on)[1]
    return Box(top / mh, (bottom + 1) / mh, left / mw, (right + 1) / mw, (float(xs.mean()) + 0.5) / mw, n / (mw * mh))


@dataclass
class Place:
    s: float = 1.0      # size (1 = as the camera sees them, never more)
    ox: float = 0.5     # the point that stays put when they are made smaller (on any edge they are cut by)
    oy: float = 1.0
    dx: float = 0.0     # how far they move sideways
    eye: float = 0.3    # where their eyes end up, for lining up the scene's eye line
    sy: Optional[float] = None   # how far down the scene is shown (moves slowly)


def place_person(box: Box, fit: Fit) -> Place:
    e = 0.015
    t_l, t_r, t_t, t_b = box.left < e, box.right > 1 - e, box.top < e, box.bottom > 1 - e
    s = 1.0
    if t_b and not t_t and not (t_l and t_r) and box.top < fit.head:
        s = (1 - fit.head) / (1 - box.top)
    s = max(0.72, min(1.0, s))
    ox = 0.0 if t_l else 1.0 if t_r else box.cx
    oy = 1.0 if t_b else box.bottom
    dx = 0.0
    if not t_l and not t_r:
        dx = max(-0.18, min(0.18, fit.spot - box.cx))
    top = oy + (box.top - oy) * s
    eye = max(0.06, top) + 0.1 * s
    return Place(s, ox, oy, dx, eye)


def scene_window(sw: int, sh: int, w: int, h: int, fit: Fit, eye_out: float) -> tuple:
    """The part of the (bigger) scene picture to show: left and top, in its pixels."""
    sx = max(0.0, min(sw - w, fit.fx * sw - w / 2))
    sy = max(0.0, min(sh - h, fit.eye * sh - eye_out * h))
    return sx, sy
