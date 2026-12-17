#!/usr/bin/env bash
# Start the MirrorCall cloud Face Swap server. Needs CLOUDFACE_SECRET (set it in the pod's environment variables).
set -euo pipefail
: "${CLOUDFACE_SECRET:?Set CLOUDFACE_SECRET in the RunPod pod settings (Environment Variables) first}"
export PORT=${PORT:-8000}
export MAX_SESSIONS=${MAX_SESSIONS:-2}
export IDLE_STOP_MIN=${IDLE_STOP_MIN:-20}     # stop the GPU after 20 idle minutes (saves money)
export SWAP_MODELS_DIR=${SWAP_MODELS_DIR:-/workspace/models}
cd /workspace/MirrorCall
python -m cloudface.server
