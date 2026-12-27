"""Copies the Virtual Worlds pictures from mirrorcall.site into mirrorcall/assets/worlds (run by the build).

They are the same free Unsplash photos the website studio offers, already checked by the website's own
build. Each file must be a real JPEG of the expected size; anything else is left out (the app then simply
doesn't offer that scene). Usage: python tools/fetch_worlds.py [--site https://mirrorcall.site] [--need 8]
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).resolve().parent.parent / "mirrorcall" / "assets" / "worlds"


def get(url: str, limit: int) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "MirrorCall-build"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read(limit + 1)
    if len(data) > limit:
        raise ValueError("too big")
    return data


def picture_size(data: bytes):
    if data[:3] != b"\xff\xd8\xff":
        return None
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    return None if img is None else (img.shape[1], img.shape[0])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="https://mirrorcall.site")
    ap.add_argument("--need", type=int, default=1)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    listed = json.loads(get(a.site.rstrip("/") + "/worlds/worlds.json", 65536)).get("scenes") or []
    kept = []
    for s in listed:
        key = str(s.get("key") or "")
        if not key or not key.replace("-", "").isalnum() or len(key) > 32:
            continue
        try:
            big = get(f"{a.site}/worlds/{key}.jpg", 1_500_000)
            small = get(f"{a.site}/worlds/{key}-small.jpg", 200_000)
        except Exception as e:
            print(f"SKIP {key}: {e}")
            continue
        bs, ss = picture_size(big), picture_size(small)
        if not bs or bs[0] != 1280 or not ss or ss != (320, 180):
            print(f"SKIP {key}: not the expected pictures ({bs}, {ss})")
            continue
        (OUT / f"{key}.jpg").write_bytes(big)
        (OUT / f"{key}-small.jpg").write_bytes(small)
        kept.append({"key": key, "title": str(s.get("title") or key)[:40]})
        print(f"SCENE {key} {bs[0]}x{bs[1]} {len(big)} bytes")
    (OUT / "worlds.json").write_text(json.dumps({"scenes": kept}), encoding="utf-8")
    (OUT / "CREDITS.txt").write_text(
        "Virtual Worlds: free photos from Unsplash under the Unsplash License (https://unsplash.com/license),\n"
        "the same pictures the MirrorCall website offers.\n", encoding="utf-8")
    print(f"Worlds ready: {len(kept)} scenes")
    return 0 if len(kept) >= a.need else 1


if __name__ == "__main__":
    sys.exit(main())
