"""User settings, saved as JSON. Unknown keys are kept so older/newer versions don't lose data."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Optional

from .paths import config_file


# settings of the removed Standard / Pro / Cloud Face twin: dropped when an older settings file is read
OBSOLETE = {"engine", "engine_mode", "show_pro_upgrade", "cloud_mode", "face_swap_only", "expression_gain",
            "head_motion_gain", "max_head_turn", "animate_face", "quality", "match_room_light",
            "cloud_enabled", "cloud_spend_limit_usd"}


@dataclass
class Settings:
    # devices
    camera_index: int = 0
    mic_device: Optional[str] = None          # name; None = system default
    audio_out_device: Optional[str] = None    # e.g. "CABLE Input (VB-Audio Virtual Cable)"

    # Face Swap / Full Look
    upgrade_contact: str = "+2348144688722"   # WhatsApp for cloud access code requests
    look_mode: str = "swap"                   # "swap" = Face Swap, "full" = Full Look (whole look)
    skin_match: bool = True                   # Face Swap: neck, arms and hands match the reference photo's skin
    swap_high_quality: bool = True            # Face Swap: sharper swap + face sharpener
    swap_keep_mouth: bool = False             # Face Swap: show my real mouth (teeth, tongue)
    local_swap_test: bool = False             # free, slow Face Swap preview on this laptop (no cloud)
    active_profile: Optional[str] = None
    smoothing: float = 0.5                    # face point smoothing: 0 (raw) .. 1 (very smooth)

    # output
    output_width: int = 1280
    output_height: int = 720
    fps: int = 20
    virtual_camera: bool = True
    call_server: str = "https://mirrorcall.site"  # MirrorCall Calls server (Start call button)
    disclosure_text: str = "Digital twin"     # wording of the small on-video tag (can't be blank)
    disclosure_corner: str = "top-right"      # where the tag sits: top-right, top-left, bottom-right, bottom-left
    custom_background: bool = False           # put my own background picture behind me (picture kept in the app folder)

    # audio processing
    voice_processing: bool = True             # noise gate + gain
    noise_gate_db: float = -45.0
    voice_converter: str = "none"             # "none" = your own voice (recommended)

    # sync
    av_sync: bool = True
    extra_video_delay_ms: int = 0             # manual fine tune

    extra: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "Settings":
        path = path or config_file()
        if not path.exists():
            return cls()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            # keep a copy of the broken file instead of silently losing it
            try:
                path.rename(path.with_suffix(".broken.json"))
            except OSError:
                pass
            return cls()
        known = {f.name for f in fields(cls)}
        s = cls(**{k: v for k, v in raw.items() if k in known and k != "extra"})
        s.extra = {k: v for k, v in raw.items() if k not in known and k not in OBSOLETE}
        s.extra.update(raw.get("extra", {}) if isinstance(raw.get("extra"), dict) else {})
        tests = s.extra.get("engine_tests")
        if isinstance(tests, dict):            # tests of removed engines mean nothing now
            s.extra["engine_tests"] = {k: v for k, v in tests.items()
                                       if k in ("cloud_swap", "local_swap", "full_look")}
        return s.validated()

    def validated(self) -> "Settings":
        clamp = lambda v, lo, hi: max(lo, min(hi, v))
        self.smoothing = clamp(float(self.smoothing), 0.0, 1.0)
        self.fps = int(clamp(int(self.fps), 5, 30))
        if (self.output_width, self.output_height) not in [(640, 360), (960, 540), (1280, 720)]:
            self.output_width, self.output_height = 1280, 720
        if self.look_mode not in ("swap", "full"):
            self.look_mode = "swap"
        from .compositor import clean_corner
        self.disclosure_corner = clean_corner(self.disclosure_corner)
        self.custom_background = bool(self.custom_background)
        return self

    def save(self, path: Optional[Path] = None) -> None:
        path = path or config_file()
        data = asdict(self)
        extra = data.pop("extra", {})
        data.update(extra)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(path)  # atomic: never leaves a half-written settings file
