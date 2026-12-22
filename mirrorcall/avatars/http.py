"""Small HTTP helper shared by the adapters (aiohttp, TLS checked, bounded time, plain-words errors)."""
from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, Optional, Tuple

import aiohttp

from .base import ProviderError

TIMEOUT_S = 60


async def request(method: str, url: str, *, headers: Optional[Dict[str, str]] = None, json_body: Any = None,
                  data: Any = None, timeout: float = TIMEOUT_S) -> Tuple[int, Any]:
    """Returns (status, parsed JSON or text). Network problems become ProviderError."""
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout)) as s:
            async with s.request(method, url, headers=headers, json=json_body, data=data) as r:
                text = await r.text()
                try:
                    body = json.loads(text) if text else {}
                except ValueError:
                    body = text
                return r.status, body
    except asyncio.TimeoutError as e:
        raise ProviderError("The provider did not answer in time. Check your internet and try again.") from e
    except aiohttp.ClientError as e:
        raise ProviderError(f"Could not reach the provider ({type(e).__name__}). Check your internet.") from e


def detail(body: Any) -> str:
    """The provider's own error text, shortened."""
    if isinstance(body, dict):
        for k in ("detail", "description", "message", "error", "kind"):
            v = body.get(k)
            if v:
                return (v if isinstance(v, str) else json.dumps(v))[:300]
        return json.dumps(body)[:300]
    return str(body)[:300]


def explain(provider: str, status: int, body: Any, key_page: str = "") -> str:
    d = detail(body)
    if status == 401:
        return f"{provider} did not accept this API key." + (f" Check it at {key_page}." if key_page else "")
    if status == 402:
        return f"Your {provider} account has no credits left. ({d})"
    if status == 403:
        return f"{provider} refused this (your plan or account may not allow it): {d}"
    if status == 404:
        return f"{provider} could not find it: {d}"
    if status == 429:
        return f"{provider} says too many requests right now. Wait a minute and try again. ({d})"
    if status >= 500:
        return f"{provider} had a problem on its side (HTTP {status}). Try again later."
    return f"{provider} answered HTTP {status}: {d}"
