#!/usr/bin/env bash
# Start MirrorCall Cloud Face. Needs CLOUDFACE_SECRET (set it in the pod's environment variables).
set -euo pipefail
: "${CLOUDFACE_SECRET:?Set CLOUDFACE_SECRET in the RunPod pod settings (Environment Variables) first}"
export LIVEPORTRAIT_DIR=${LIVEPORTRAIT_DIR:-/workspace/LivePortrait}
export PORT=${PORT:-8000}
export MAX_SESSIONS=${MAX_SESSIONS:-2}
export IDLE_STOP_MIN=${IDLE_STOP_MIN:-20}     # stop the GPU after 20 idle minutes (saves money)
cd /workspace/MirrorCall
python -m cloudface.server
