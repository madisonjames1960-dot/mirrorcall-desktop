"""MirrorCall - a live, consent-based digital twin for video calls."""
import os as _os

_os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")  # quiet camera-probing messages

APP_NAME = "MirrorCall"
__version__ = "0.6.0"
