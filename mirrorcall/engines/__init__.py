"""Engine registry. Add new engines here; the UI lists them with their availability."""
from __future__ import annotations

from typing import Dict, Optional, Type

from .base import EngineParams, EngineUnavailable, TwinEngine
from .lite_warp import LiteWarpEngine
from .cloud_face import CloudFaceEngine
from .pro_local import ProLocalEngine


ENGINES: Dict[str, Type[TwinEngine]] = {
    LiteWarpEngine.name: LiteWarpEngine,
    ProLocalEngine.name: ProLocalEngine,
    CloudFaceEngine.name: CloudFaceEngine,
}


def create(name: str, quality: str = "medium") -> TwinEngine:
    cls = ENGINES.get(name, LiteWarpEngine)
    reason = cls.availability()
    if reason:
        raise EngineUnavailable(reason)
    if cls is LiteWarpEngine:
        return LiteWarpEngine(quality)
    return cls()


__all__ = ["ENGINES", "create", "EngineParams", "EngineUnavailable", "TwinEngine", "LiteWarpEngine", "ProLocalEngine"]
