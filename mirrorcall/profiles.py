"""Twin profiles: reference photo + landmarks + consent record, all encrypted on disk."""
from __future__ import annotations

import io
import json
import re
import shutil
import time
import uuid
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from .paths import profiles_dir
from .secure_store import SecureStore, secure_delete
from . import tracking

CONSENT_TEXT = (
    "I confirm that I am the person in this photo, or I have their written permission. "
    "I will only use this twin with a visible AI disclosure, and never to deceive or impersonate anyone."
)


@dataclass
class ConsentRecord:
    full_name: str
    statement: str
    accepted_at: float
    live_check_passed: bool
    app_version: str


@dataclass
class PhotoCheck:
    ok: bool
    problems: List[str]
    warnings: List[str]
    landmarks: Optional[np.ndarray] = None


def check_photo(rgb: np.ndarray) -> PhotoCheck:
    """Plain-language quality checks before a photo becomes a twin."""
    problems, warnings = [], []
    h, w = rgb.shape[:2]
    if min(h, w) < 256:
        problems.append("Photo is too small. Use at least 512 x 512 pixels.")
    lm = tracking.detect_once(rgb)
    if lm is None:
        problems.append("No face found. Use a clear, front-facing photo with good light.")
        return PhotoCheck(False, problems, warnings, None)
    m = tracking.metrics(lm)
    face_h = float(np.linalg.norm(lm[10, :2] - lm[152, :2]))
    if face_h < 0.25 * h:
        warnings.append("Face is small in the photo. Crop closer (head and shoulders) for better detail.")
    if abs(m.yaw) > 0.25:
        warnings.append("Face is turned to the side. A straight, front-facing photo works best.")
    if m.eye_open < 0.18:
        warnings.append("Eyes look closed or half closed. Use a photo with open eyes.")
    if m.mouth_open > 0.08:
        warnings.append("Mouth is open in the photo. A relaxed, closed mouth gives the most natural speech.")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    sharp = cv2.Laplacian(gray, cv2.CV_64F).var()
    if sharp < 40:
        warnings.append("Photo looks blurry. A sharper photo will look more real.")
    bright = float(gray.mean())
    if bright < 60:
        warnings.append("Photo is dark. Use more light.")
    elif bright > 210:
        warnings.append("Photo is very bright. Avoid strong light on the face.")
    return PhotoCheck(not problems, problems, warnings, lm)


MAX_SIDE_PHOTOS = 2


def check_side_photo(rgb: np.ndarray, front_landmarks: Optional[np.ndarray] = None) -> PhotoCheck:
    """Checks for an optional extra photo with the head turned to one side."""
    problems, warnings = [], []
    h, w = rgb.shape[:2]
    if min(h, w) < 256:
        problems.append("Photo is too small. Use at least 512 x 512 pixels.")
    lm = tracking.detect_once(rgb)
    if lm is None:
        problems.append("No face found. Turn your head only a little (about a quarter turn) and keep good light.")
        return PhotoCheck(False, problems, warnings, None)
    m = tracking.metrics(lm)
    front_yaw = tracking.metrics(front_landmarks).yaw if front_landmarks is not None else 0.0
    turn = abs(m.yaw - front_yaw)
    if turn < 0.15:
        problems.append("This looks like a front photo. For a side photo, turn your head a quarter to one side.")
    elif turn > 0.95:
        warnings.append("Head is turned very far. A smaller turn (about a quarter) blends better.")
    if m.eye_open < 0.15:
        warnings.append("Eyes look closed. Use a photo with open eyes.")
    if m.mouth_open > 0.08:
        warnings.append("Mouth is open. A relaxed, closed mouth works best.")
    return PhotoCheck(not problems, problems, warnings, lm)


@dataclass
class ProfileInfo:
    id: str
    name: str
    created_at: float
    side_photos: int = 0
    body_clips: tuple = ()          # e.g. ("idle", "hand") - recorded full body videos


class ProfileManager:
    def __init__(self, store: Optional[SecureStore] = None, root: Optional[Path] = None):
        self.store = store or SecureStore()
        self.root = root or profiles_dir()

    def _dir(self, pid: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{32}", pid):
            raise ValueError("bad profile id")
        return self.root / pid

    def create(self, name: str, rgb: np.ndarray, landmarks: np.ndarray, consent: ConsentRecord) -> str:
        if not consent.full_name.strip() or not consent.live_check_passed:
            raise PermissionError("Consent and live check are required to create a twin.")
        pid = uuid.uuid4().hex
        d = self._dir(pid)
        d.mkdir(parents=True)
        ok, png = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if not ok:
            raise ValueError("Could not encode photo")
        buf = io.BytesIO()
        np.save(buf, landmarks.astype(np.float32))
        self.store.write(d / "photo.png.enc", png.tobytes())
        self.store.write(d / "landmarks.npy.enc", buf.getvalue())
        meta = {"id": pid, "name": name, "created_at": time.time(), "consent": asdict(consent)}
        self.store.write(d / "profile.json.enc", json.dumps(meta).encode())
        return pid

    def list(self) -> List[ProfileInfo]:
        out = []
        for d in sorted(self.root.iterdir()) if self.root.exists() else []:
            f = d / "profile.json.enc"
            if f.exists():
                try:
                    m = json.loads(self.store.read(f))
                    out.append(ProfileInfo(m["id"], m["name"], m["created_at"], len(self._side_files(d)),
                                           tuple(sorted(f.name.split("_")[1].split(".")[0]
                                                        for f in d.glob("body_*.npz.enc")))))
                except Exception:
                    continue
        return sorted(out, key=lambda p: p.created_at)

    def load(self, pid: str):
        d = self._dir(pid)
        png = np.frombuffer(self.store.read(d / "photo.png.enc"), np.uint8)
        rgb = cv2.cvtColor(cv2.imdecode(png, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        lm = np.load(io.BytesIO(self.store.read(d / "landmarks.npy.enc")))
        meta = json.loads(self.store.read(d / "profile.json.enc"))
        return rgb, lm, meta

    # ----- optional full body videos (encrypted like the photo) -----
    def save_body_clip(self, pid: str, clip) -> None:
        from .body.clips import KINDS
        if clip.kind not in KINDS:
            raise ValueError("unknown body video type")
        d = self._dir(pid)
        if not d.exists():
            raise FileNotFoundError("Twin not found")
        self.store.write(d / f"body_{clip.kind}.npz.enc", clip.to_bytes())

    def load_body_clips(self, pid: str) -> dict:
        from .body.clips import BodyClip
        d = self._dir(pid)
        out = {}
        for f in sorted(d.glob("body_*.npz.enc")):
            try:
                c = BodyClip.from_bytes(self.store.read(f))
                out[c.kind] = c
            except Exception:
                continue                      # a damaged video is skipped, never crashes a session
        return out

    def clear_body_clips(self, pid: str, kind: Optional[str] = None) -> int:
        d = self._dir(pid)
        n = 0
        for f in list(d.glob(f"body_{kind or '*'}.npz.enc")):
            secure_delete(f)
            n += 1
        return n

    # ----- optional side photos -----
    @staticmethod
    def _side_files(d: Path):
        return sorted(d.glob("side_*.png.enc"))

    def add_side_photo(self, pid: str, rgb: np.ndarray, landmarks: np.ndarray) -> int:
        d = self._dir(pid)
        if not (d / "profile.json.enc").exists():
            raise FileNotFoundError("Twin not found")
        existing = self._side_files(d)
        if len(existing) >= MAX_SIDE_PHOTOS:
            raise ValueError(f"A twin can have at most {MAX_SIDE_PHOTOS} side photos. Remove them first.")
        n = 1 if not existing else int(existing[-1].name.split("_")[1].split(".")[0]) + 1
        ok, png = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if not ok:
            raise ValueError("Could not encode photo")
        buf = io.BytesIO()
        np.save(buf, landmarks.astype(np.float32))
        self.store.write(d / f"side_{n}.png.enc", png.tobytes())
        self.store.write(d / f"side_{n}.npy.enc", buf.getvalue())
        return len(existing) + 1

    def load_side_photos(self, pid: str):
        d = self._dir(pid)
        out = []
        for f in self._side_files(d):
            try:
                png = np.frombuffer(self.store.read(f), np.uint8)
                rgb = cv2.cvtColor(cv2.imdecode(png, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                lm = np.load(io.BytesIO(self.store.read(f.with_name(f.name.replace(".png.enc", ".npy.enc")))))
                out.append((rgb, lm))
            except Exception:
                continue  # a damaged extra photo is skipped, the twin still works
        return out

    def clear_side_photos(self, pid: str) -> int:
        d = self._dir(pid)
        n = 0
        for f in list(d.glob("side_*.enc")):
            secure_delete(f)
            n += 1
        return n // 2

    def delete(self, pid: str) -> None:
        d = self._dir(pid)
        if d.exists():
            for f in d.iterdir():
                secure_delete(f)
            shutil.rmtree(d, ignore_errors=True)

    def delete_all(self) -> int:
        n = 0
        for p in self.list():
            self.delete(p.id)
            n += 1
        return n

    def export(self, pid: str, zip_path: Path) -> Path:
        """Export a profile UNENCRYPTED to a zip the user chose (their own copy)."""
        rgb, lm, meta = self.load(pid)
        ok, png = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("photo.png", png.tobytes())
            z.writestr("profile.json", json.dumps(meta, indent=2))
            buf = io.BytesIO()
            np.save(buf, lm)
            z.writestr("landmarks.npy", buf.getvalue())
            for i, (srgb, _) in enumerate(self.load_side_photos(pid), 1):
                ok, spng = cv2.imencode(".png", cv2.cvtColor(srgb, cv2.COLOR_RGB2BGR))
                if ok:
                    z.writestr(f"side_photo_{i}.png", spng.tobytes())
        return zip_path
