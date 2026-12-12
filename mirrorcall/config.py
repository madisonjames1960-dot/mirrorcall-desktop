"""User settings, saved as JSON. Unknown keys are kept so older/newer versions don't lose data."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Optional

from .paths import config_file


@dataclass
class Settings:
    # devices
    camera_index: int = 0
    mic_device: Optional[str] = None          # name; None = system default
    audio_out_device: Optional[str] = None    # e.g. "CABLE Input (VB-Audio Virtual Cable)"

    # twin
    engine: str = "lite"
    engine_mode: str = "auto"                 # auto = best engine proven to work on this computer
    upgrade_contact: str = "+2348144688722"   # WhatsApp for Cloud upgrade requests
    show_pro_upgrade: bool = False
    cloud_mode: str = "face"                  # face = photo comes alive | swap = your body, new face
    face_swap_only: bool = True               # this build is a Face Swap app (Standard twin etc. hidden)
    outfit: str = ""                          # Face Swap: outfit key ("" = my own clothes)
    outfit_fabric: str = ""                   # Face Swap: my own fabric picture for the outfit (path)
    skin_match: bool = True                   # Face Swap: neck, arms and hands match the new face
    swap_high_quality: bool = True            # Face Swap: sharper swap + face sharpener
    swap_keep_mouth: bool = False             # Face Swap: show my real mouth (teeth, tongue)
    local_swap_test: bool = False             # free, slow Face Swap preview on this laptop (no cloud)            # local Pro option (own NVIDIA card) - off: Cloud only
    active_profile: Optional[str] = None
    expression_gain: float = 1.0              # 0.5 .. 1.5
    head_motion_gain: float = 1.0             # 0 .. 1.5
    smoothing: float = 0.5                    # 0 (raw) .. 1 (very smooth)
    max_head_turn: float = 0.18               # clamp of local deformation, fraction of face size
    animate_face: bool = True

    # output
    output_width: int = 1280
    output_height: int = 720
    fps: int = 20
    virtual_camera: bool = True
    quality: str = "auto"                     # auto | low | medium | high
    match_room_light: bool = True             # twin follows big changes in your room light
    call_server: str = "https://mirrorcall.site"  # MirrorCall Calls server (Start call button)
    disclosure_text: str = "Digital twin"     # wording of the small on-video tag (can't be blank)

    # audio processing
    voice_processing: bool = True             # noise gate + gain
    noise_gate_db: float = -45.0
    voice_converter: str = "none"             # "none" = your own voice (recommended)

    # sync
    av_sync: bool = True
    extra_video_delay_ms: int = 0             # manual fine tune

    # cloud (off; never used without explicit approval)
    cloud_enabled: bool = False
    cloud_spend_limit_usd: float = 0.0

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
        s.extra = {k: v for k, v in raw.items() if k not in known}
        s.extra.update(raw.get("extra", {}) if isinstance(raw.get("extra"), dict) else {})
        return s.validated()

    def validated(self) -> "Settings":
        clamp = lambda v, lo, hi: max(lo, min(hi, v))
        self.expression_gain = clamp(float(self.expression_gain), 0.0, 2.0)
        self.head_motion_gain = clamp(float(self.head_motion_gain), 0.0, 2.0)
        self.smoothing = clamp(float(self.smoothing), 0.0, 1.0)
        self.max_head_turn = clamp(float(self.max_head_turn), 0.05, 0.4)
        self.fps = int(clamp(int(self.fps), 5, 30))
        if (self.output_width, self.output_height) not in [(640, 360), (960, 540), (1280, 720)]:
            self.output_width, self.output_height = 1280, 720
        if self.quality not in ("auto", "low", "medium", "high"):
            self.quality = "auto"
        return self

    def save(self, path: Optional[Path] = None) -> None:
        path = path or config_file()
        data = asdict(self)
        extra = data.pop("extra", {})
        data.update(extra)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(path)  # atomic: never leaves a half-written settings file
