"""AI avatar engines: external providers that make a live talking digital human from one photo.

Adding a provider later = one adapter file (a subclass of base.AvatarProvider) + one line in PROVIDERS.
Nothing else in MirrorCall changes. Providers never depend on each other, and MirrorCall's own looks
(Face Swap and Full Look) never depend on them: a missing key or a provider outage only affects that
one provider.
"""
from __future__ import annotations

from typing import Dict, Optional, Type

from .base import (CONFIGURED, CONNECTED, CONNECTING, ERROR, GENERATING, KEY_MISSING, NOT_CONFIGURED,
                   AvatarProvider, Capabilities, ProviderError)
from .keys import AvatarState, Credentials


def _providers() -> Dict[str, Type[AvatarProvider]]:
    from .anam import AnamProvider
    from .did import DIDProvider
    from .lemonslice import LemonSliceProvider
    return {p.id: p for p in (LemonSliceProvider, AnamProvider, DIDProvider)}


PROVIDERS: Dict[str, Type[AvatarProvider]] = _providers()


def status_of(pid: str, creds: Optional[Credentials] = None, state: Optional[AvatarState] = None) -> str:
    """Set-up status of a provider (live statuses - Connecting, Connected, Generating - come from a session)."""
    cls = PROVIDERS[pid]
    c = (creds or Credentials()).get(pid)
    if not c:
        return NOT_CONFIGURED
    if cls.missing(c):
        return KEY_MISSING
    t = (state or AvatarState()).test_result(pid)
    if t and not t.get("ok"):
        return ERROR
    return CONFIGURED


# MirrorCall's own engines, shown first in the picker under the names the user knows them by.
# (There are no separate "Standard" / "Pro" engines in the code any more: 0.2.0 kept Face Swap and
# Full Look. Standard = Face Swap, Pro = Full Look. They are set up on the Upgrades page, unchanged.)
BUILTIN = (
    ("standard", "Standard - Face Swap", "swap",
     "Your real body and room, with the face from your photo. Webcam-driven. Set up on the Upgrades page."),
    ("pro", "Pro - Full Look (Xmax or Decart)", "full",
     "The photo takes over your whole look, live from your webcam. Set up on the Upgrades page."),
)

__all__ = ["PROVIDERS", "BUILTIN", "status_of", "AvatarProvider", "Capabilities", "ProviderError",
           "NOT_CONFIGURED", "KEY_MISSING", "CONFIGURED", "CONNECTING", "CONNECTED", "GENERATING", "ERROR"]
