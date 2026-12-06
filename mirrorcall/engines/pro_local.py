"""Pro engine: photo-real LivePortrait on THIS computer's NVIDIA graphics card (Pro Pack).

It is Cloud Face pointed at a private server on 127.0.0.1 (see pro_pack.py): same face crop,
same paste-back, same lip-sync and the same safety net - if anything fails, the pipeline switches
to Standard and the call continues.
"""
from __future__ import annotations

import os
from typing import Optional

from .. import pro_pack
from .base import EngineUnavailable
from .cloud_face import CloudFaceEngine


class ProLocalEngine(CloudFaceEngine):
    name = "liveportrait"
    title = "Pro (photo-real, this computer's NVIDIA GPU)"
    description = "Photo-real face and head, made on this computer's NVIDIA graphics card. No internet needed."
    needs_gpu = True
    needs_test = True
    rank = 30                 # best when it passes the speed test here: no network delay, no hours used
    OUT_SIZE = 512            # no internet in between, so use the model's full detail

    @classmethod
    def availability(cls) -> Optional[str]:
        why = pro_pack.problem()
        if why:
            return why
        if os.environ.get("MIRRORCALL_PRO_ALLOW_CPU") == "1":
            return None                        # tests only: run on the processor (very slow)
        from ..upgrades import nvidia_gpus
        if not nvidia_gpus():
            return "No working NVIDIA graphics card found (Pro needs one, with its driver installed)."
        return None

    def __init__(self, quality: str = "medium", server=None, client_factory=None):
        reason = self.availability()
        if reason:
            raise EngineUnavailable(reason)
        self._server = server or pro_pack.server()
        try:
            self._server.ensure()
        except RuntimeError as e:
            raise EngineUnavailable(str(e))
        super().__init__(quality, code=self._server.access_code(), client_factory=client_factory,
                         out_size=self.OUT_SIZE)

    @property
    def stats(self) -> dict:
        s = super().stats
        s.pop("left_h", None)                  # no hours on your own computer
        return s
