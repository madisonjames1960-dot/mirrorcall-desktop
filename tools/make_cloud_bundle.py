"""Build MirrorCall-CloudFace-Server.sh: ONE file that installs and runs the Cloud Face GPU server.

    python tools/make_cloud_bundle.py  ->  dist/MirrorCall-CloudFace-Server.sh

The seller uploads that file to a RunPod pod and runs one command. It carries the face server and
the Phase A test code inside it (no git, no GitHub access needed on the pod).
"""
from __future__ import annotations

import base64
import io
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ["cloudface", "mirrorcall"]
SKIP_DIRS = {"__pycache__", "ui", "assets_unused"}

TEMPLATE = r'''#!/usr/bin/env bash
# MirrorCall Cloud Face GPU server - version __VERSION__ - one file, everything inside.
#
#   bash MirrorCall-CloudFace-Server.sh install          one-time set-up (about 5-10 minutes)
#   bash MirrorCall-CloudFace-Server.sh start            start the server (needs CLOUDFACE_SECRET)
#   bash MirrorCall-CloudFace-Server.sh auto             install if needed, then start (RunPod start command)
#   bash MirrorCall-CloudFace-Server.sh code NAME HOURS [DAYS]   make a customer access code
#   bash MirrorCall-CloudFace-Server.sh phase-a          quality/speed test on /workspace/phase_a/input
#   bash MirrorCall-CloudFace-Server.sh clean            delete test photos/videos from this server
set -euo pipefail
BASE=${MIRRORCALL_BASE:-/workspace}
APP="$BASE/mirrorcall_server"
LP="$BASE/LivePortrait"
LP_COMMIT=9b294b3d0536135442ea73cb01e6cb3ca7029dd3
HF=https://huggingface.co/KwaiVGI/LivePortrait/resolve/main/liveportrait
WEIGHTS="base_models/appearance_feature_extractor.pth base_models/motion_extractor.pth base_models/spade_generator.pth base_models/warping_module.pth retargeting_models/stitching_retargeting_module.pth"
# SHA-256 of the model files MirrorCall was tested with (they load via pickle: never run a changed file)
SUMS="5279bb8654293dbdf327030b397f107237dd9212fb11dd75b83dfb635211ceb5  base_models/appearance_feature_extractor.pth
251e6a94ad667a1d0c69526d292677165110ef7f0cf0f6d199f0e414e8aa0ca5  base_models/motion_extractor.pth
4780afc7909a9f84e24c01d73b31a555ef651521a1fe3b2429bd04534d992aee  base_models/spade_generator.pth
2f61a6f265fe344f14132364859a78bdbbc2068577170693da57fb96d636e282  base_models/warping_module.pth
3652d5a3f95099141a56986aaddec92fadf0a73c87a20fac9a2c07c32b28b611  retargeting_models/stitching_retargeting_module.pth"
PY=${PYTHON:-python3}

extract() {
  mkdir -p "$APP"
  sed -n '/^__PAYLOAD__$/,$p' "$0" | tail -n +2 | base64 -d | tar -xz -C "$APP"
}

install() {
  echo "== 1/4 Unpacking MirrorCall server __VERSION__"
  extract
  echo "== 2/4 Python packages"
  (apt-get update -qq && apt-get install -y -qq libgl1 libglib2.0-0 >/dev/null 2>&1) || true
  $PY -m pip uninstall -y -q opencv-python-headless opencv-python 2>/dev/null || true
  $PY -m pip install -q "numpy<2" "opencv-contrib-python==4.10.0.84" "mediapipe==0.10.21" scipy pyyaml rich \
      "aiohttp==3.14.5" cryptography psutil
  echo "== 3/4 LivePortrait (MIT licence)"
  if [ ! -d "$LP/src" ]; then
    rm -rf "$LP" "$BASE/lp.zip"
    curl -fsSL -o "$BASE/lp.zip" "https://github.com/KlingTeam/LivePortrait/archive/$LP_COMMIT.zip"
    (cd "$BASE" && $PY -c "import zipfile; zipfile.ZipFile('lp.zip').extractall('.')" && mv "LivePortrait-$LP_COMMIT" "$LP")
    rm -f "$BASE/lp.zip"
  fi
  echo "== 4/4 Model files (about 500 MB)"
  for w in $WEIGHTS; do
    f="$LP/pretrained_weights/liveportrait/$w"
    if [ ! -s "$f" ]; then mkdir -p "$(dirname "$f")"; curl -fsSL --retry 3 -o "$f" "$HF/$w"; fi
  done
  (cd "$LP/pretrained_weights/liveportrait" && echo "$SUMS" | sha256sum -c -) || { echo "MODEL FILES DO NOT MATCH - stopping"; exit 1; }
  cd "$APP" && LIVEPORTRAIT_DIR="$LP" $PY -c "from cloudface.renderers import LivePortraitRenderer; r=LivePortraitRenderer(); print('GPU check OK:', r.gpu)"
  touch "$BASE/.mirrorcall_installed___VERSION__"
  echo "Installed."
}

start() {
  : "${CLOUDFACE_SECRET:?Set CLOUDFACE_SECRET (a long random password) in the pod environment variables first}"
  extract
  cd "$APP"
  export LIVEPORTRAIT_DIR="$LP" PORT=${PORT:-8000} MAX_SESSIONS=${MAX_SESSIONS:-2} IDLE_STOP_MIN=${IDLE_STOP_MIN:-20}
  export CLOUDFACE_USAGE="$BASE/cloudface_usage.json"
  if [ -n "${RUNPOD_POD_ID:-}" ]; then
    echo "Your server address:  https://${RUNPOD_POD_ID}-${PORT}.proxy.runpod.net"
    echo "Delay test page:      https://${RUNPOD_POD_ID}-${PORT}.proxy.runpod.net/latency"
  fi
  exec $PY -m cloudface.server
}

case "${1:-}" in
  install) install ;;
  start) start ;;
  auto) [ -f "$BASE/.mirrorcall_installed___VERSION__" ] || install; start ;;
  code)
    : "${CLOUDFACE_SECRET:?Set CLOUDFACE_SECRET first}"
    extract
    srv="${SERVER_URL:-https://${RUNPOD_POD_ID:-YOUR-POD-ID}-${PORT:-8000}.proxy.runpod.net}"
    cd "$APP" && $PY -m cloudface.make_code --server "$srv" --customer "${2:?name}" --hours "${3:?hours}" --days "${4:-30}" ;;
  phase-a)
    [ -f "$BASE/.mirrorcall_installed___VERSION__" ] || install
    extract
    mkdir -p "$BASE/phase_a/input"
    cd "$APP" && LIVEPORTRAIT_DIR="$LP" $PY -m cloudface.phase_a --photo "$BASE/phase_a/input/me.jpg" --out "$BASE/phase_a/results"
    (cd "$BASE/phase_a" && $PY -c "import shutil; shutil.make_archive('results', 'zip', 'results')")
    echo "Download $BASE/phase_a/results.zip" ;;
  clean) rm -rf "$BASE/phase_a"; echo "Test photos, videos and results deleted from this server." ;;
  *) sed -n '2,10p' "$0" ;;
esac
exit 0
__PAYLOAD__
'''


def build(out: Path) -> Path:
    sys.path.insert(0, str(ROOT))
    from mirrorcall import __version__
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for top in INCLUDE:
            for p in sorted((ROOT / top).rglob("*")):
                rel = p.relative_to(ROOT)
                if any(part in SKIP_DIRS for part in rel.parts) or p.is_dir():
                    continue
                if p.suffix in (".py", ".png", ".jpg", ".sh"):
                    tar.add(p, arcname=str(rel))
    payload = base64.encodebytes(buf.getvalue()).decode()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(TEMPLATE.replace("__VERSION__", __version__) + payload, newline="\n")
    out.chmod(0o755)
    return out


if __name__ == "__main__":
    print(build(ROOT / "dist" / "MirrorCall-CloudFace-Server.sh"))
