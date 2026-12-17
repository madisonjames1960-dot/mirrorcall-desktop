"""Engine registry: Face Swap (cloud GPU or this laptop) and Full Look. The UI lists them with their availability."""
from __future__ import annotations

from typing import Dict, Type

from .base import EngineParams, EngineUnavailable, TwinEngine
from .cloud_swap import CloudSwapEngine
from .local_swap import LocalSwapEngine
from .full_look import FullLookEngine


ENGINES: Dict[str, Type[TwinEngine]] = {
    CloudSwapEngine.name: CloudSwapEngine,
    LocalSwapEngine.name: LocalSwapEngine,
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
