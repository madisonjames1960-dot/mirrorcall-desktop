"""Plug-in interface for the engines (Face Swap and Full Look).

Every engine gets the reference photo once, then the webcam picture and face points every frame,
and returns the picture to show.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class EngineParams:
    """Per-frame options for an engine (none are needed today; kept so engines share one interface)."""


class EngineUnavailable(RuntimeError):
    """Raised when an engine cannot run on this computer (missing models, no GPU...)."""


class TwinEngine(ABC):
    name: str = "base"
    title: str = "Base"
    description: str = ""
    needs_test: bool = False   # only used after a real connection test passes
    wants_camera: bool = False  # gets the webcam picture every frame (feed_camera)
    real_scene: bool = False    # the output is your real room (Face Swap / Full Look)

    @classmethod
    def availability(cls) -> Optional[str]:
        """None if usable here, else a plain-language reason why not."""
        return None

    @abstractmethod
    def load_reference(self, rgb: np.ndarray, landmarks: np.ndarray) -> None:
        """Prepare the twin from the reference photo and its landmarks."""

    @abstractmethod
    def set_neutral(self, driver_landmarks: np.ndarray) -> None:
        """Store the user's relaxed face from the camera (calibration)."""

    @abstractmethod
    def render(self, driver_landmarks: Optional[np.ndarray], params: EngineParams) -> np.ndarray:
        """Return an RGB frame of the twin. driver_landmarks None = no face seen (hold still pose)."""

    @property
    def ready(self) -> bool:
        return False

    @property
    def calibrated(self) -> bool:
        return False
