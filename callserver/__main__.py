"""Start the call server.

    python -m callserver                 # local: http://localhost:8765, opens the host page
    python -m callserver --public        # listen on all networks (for online hosting)

Host key: taken from MIRRORCALL_HOST_KEY, otherwise created once and saved in
your MirrorCall data folder (call_host_key.txt). Keep it private: anyone with it
can create call links on your server.
"""
from __future__ import annotations

import argparse
import logging
import os
import secrets
import webbrowser
from pathlib import Path

from aiohttp import web

from .server import build_app, ice_from_env


def _key_file() -> Path:
    try:
        from mirrorcall.paths import data_dir
        return data_dir() / "call_host_key.txt"
    except Exception:
        p = Path.home() / ".mirrorcall"
        p.mkdir(exist_ok=True)
        return p / "call_host_key.txt"


def load_host_key() -> str:
    env = os.environ.get("MIRRORCALL_HOST_KEY", "").strip()
    if env:
        return env
    f = _key_file()
    if f.exists():
        key = f.read_text(encoding="utf-8").strip()
        if len(key) >= 16:
            return key
    key = secrets.token_urlsafe(24)
    f.write_text(key, encoding="utf-8")
    return key


def main() -> None:
    ap = argparse.ArgumentParser(prog="callserver")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8765)))
    ap.add_argument("--public", action="store_true", help="listen on all networks")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    key = load_host_key()
    host = "0.0.0.0" if (args.public or os.environ.get("PORT")) else "127.0.0.1"
    url = f"http://localhost:{args.port}/host#key={key}"
    print("\n MirrorCall Calls is running.")
    print(f" Host page: {url}")
    print(" Keep this window open during your call. Close it to stop.\n")
    if not args.no_browser and host == "127.0.0.1":
        webbrowser.open(url)
    web.run_app(build_app(key, ice_from_env()), host=host, port=args.port, print=None)


if __name__ == "__main__":
    main()
