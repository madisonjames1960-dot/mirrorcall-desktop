"""Where MirrorCall keeps its files (per user, never inside the install folder)."""
import os
import sys
from pathlib import Path

from . import APP_NAME


def data_dir() -> Path:
    override = os.environ.get("MIRRORCALL_HOME")
    if override:
        base = Path(override)
    elif sys.platform == "win32":
        base = Path(os.environ.get("APPDATA", Path.home())) / APP_NAME
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support" / APP_NAME
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / APP_NAME
    base.mkdir(parents=True, exist_ok=True)
    return base


def profiles_dir() -> Path:
    p = data_dir() / "profiles"
    p.mkdir(parents=True, exist_ok=True)
    return p


def config_file() -> Path:
    return data_dir() / "settings.json"


def log_file() -> Path:
    return data_dir() / "mirrorcall.log"
