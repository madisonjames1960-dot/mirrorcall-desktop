"""Engine registry. Add new engines here; the UI lists them with their availability."""
from __future__ import annotations

from typing import Dict, Optional, Type

from .base import EngineParams, EngineUnavailable, TwinEngine
from .lite_warp import LiteWarpEngine
from .cloud_face import CloudFaceEngine
from .cloud_swap import CloudSwapEngine
from .local_swap import LocalSwapEngine
from .full_look import FullLookEngine


class LivePortraitEngine(TwinEngine):
    """Slot for the photo-real GPU engine (planned upgrade).

    It is listed so you can see the upgrade path, but it is NOT implemented in this version
    and reports itself as unavailable. It will be added when a CUDA GPU (local or rented) exists.
    """
    name = "liveportrait"
    title = "Pro (photo-real, NVIDIA GPU)"
    description = "Much more photo-real face and head. Runs on this computer's NVIDIA graphics card."
    needs_gpu = True
    rank = 10

    @classmethod
    def availability(cls) -> Optional[str]:
        return "Not included yet. Needs an NVIDIA GPU (planned upgrade)."

    def load_reference(self, rgb, landmarks):
        raise EngineUnavailable(self.availability())

    def set_neutral(self, driver_landmarks):
        raise EngineUnavailable(self.availability())

    def render(self, driver_landmarks, params):
        raise EngineUnavailable(self.availability())


ENGINES: Dict[str, Type[TwinEngine]] = {
    LiteWarpEngine.name: LiteWarpEngine,
    LivePortraitEngine.name: LivePortraitEngine,
    CloudFaceEngine.name: CloudFaceEngine,
    CloudSwapEngine.name: CloudSwapEngine,
    LocalSwapEngine.name: LocalSwapEngine,
    FullLookEngine.name: FullLookEngine,
}


def create(name: str, quality: str = "medium") -> TwinEngine:
    cls = ENGINES.get(name, LiteWarpEngine)
    reason = cls.availability()
    if reason:
        raise EngineUnavailable(reason)
    if cls is LiteWarpEngine:
        return LiteWarpEngine(quality)
    return cls()


__all__ = ["ENGINES", "create", "EngineParams", "EngineUnavailable", "TwinEngine", "LiteWarpEngine"]
