"""Plug-in interface for twin engines.

Every engine gets the reference photo once, then live face landmarks every frame,
and returns an image. New engines (e.g. LivePortrait on a GPU) only need to implement this.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class EngineParams:
    expression_gain: float = 1.0
    head_motion_gain: float = 1.0
    max_deform: float = 0.18
    animate_face: bool = True


class EngineUnavailable(RuntimeError):
    """Raised when an engine cannot run on this computer (missing models, no GPU...)."""


class TwinEngine(ABC):
    name: str = "base"
    title: str = "Base"
    description: str = ""
    needs_gpu: bool = False
    rank: int = 0            # higher = better quality; auto mode picks the best proven engine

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
