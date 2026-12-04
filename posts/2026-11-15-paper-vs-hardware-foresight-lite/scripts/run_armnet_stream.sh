#!/usr/bin/env bash
# WS-251 ArmnetBench streaming extraction on the Orin (PROTOCOL section 7, deviation 4). Args go to armnet_stream.py.
#   MODELS=dinov3,lewm projects/foresight/run_armnet_stream.sh [--limit N]
# Video files are fetched to ~/scratch/WS-251/stream and deleted after their last episode; features to ~/scratch/WS-251/armnet.
set -uo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
MODELS=${MODELS:-dinov3,lewm}
META=$(ls -d "$HOME"/.cache/huggingface/hub/datasets--armnet--armnetbench_v01_lerobot_so101/snapshots/*/meta | head -1)
CMETA=/root${META#$HOME}
S=$HOME/scratch/WS-251; OUT=${OUT:-$S/armnet}; ST=$S/stream
LOG=${LOG:-$REPO/journal/workstack/runs/WS-251/armnet_stream.log}
mkdir -p "$OUT" "$ST" "$(dirname "$LOG")"
flock -w 7200 ~/scratch/gpu.lock timeout -k 30 ${TOTAL:-172800} docker run --rm -i --runtime nvidia --memory 8g --memory-swap 8g \
  --network host --ipc host -v "$HOME/.cache/huggingface:/root/.cache/huggingface" -v "$HOME/wm_data:$HOME/wm_data:ro" \
  -v "$HOME/gate/pydeps-w1:/opt/pydeps-w1:ro" -v "$HOME/gate/pydeps:/opt/gate-pydeps:ro" \
  -v "$REPO:/work:ro" -v "$OUT:/out" -v "$ST:/stream" -w /work -e PYTHONUNBUFFERED=1 \
  -e PYTHONPATH=/opt/pydeps-w1:/work/shared/gate:/opt/gate-pydeps lerobot-jetson-wm:rc \
  bash -c 'python projects/foresight/armnet_stream.py --models '"$MODELS"' --meta '"$CMETA"' --folds projects/foresight/folds.json --stream /stream --out /out "$@"; rc=$?; chown -R '"$(id -u):$(id -g)"' /out /stream; exit $rc' _ "$@" >>"$LOG" 2>&1
rc=$?; echo "$(date +%F\ %T) exit $rc" >>"$LOG"; exit $rc
