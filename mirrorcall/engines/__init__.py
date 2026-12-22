"""Engine registry. Since 0.6.0 MirrorCall has one look: Full Look (Xmax or Decart)."""
from __future__ import annotations

from typing import Dict, Type

from .base import EngineParams, EngineUnavailable, TwinEngine
from .full_look import FullLookEngine


ENGINES: Dict[str, Type[TwinEngine]] = {
    FullLookEngine.name: FullLookEngine,
}


def create(name: str) -> TwinEngine:
    cls = ENGINES.get(name)
    if cls is None:
        raise EngineUnavailable(f"Unknown engine: {name}")
    reason = cls.availability()
    if reason:
        raise EngineUnavailable(reason)
    return cls()


__all__ = ["ENGINES", "create", "EngineParams", "EngineUnavailable", "TwinEngine"]
