#!/usr/bin/env bash
# WS-251 feature extraction in lerobot-jetson-wm:rc (read-only use), --memory 8g, GPU lock, HF offline.
#   projects/foresight/run_extract.sh vjepa2|dinov3 [extra extract_features.py args...]
set -uo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
MODEL=$1; shift
REV=$(python3 -c "import json;print(json.load(open('$REPO/data/FACTS.json'))['rollouts']['revision'])")
SNAP=/root/.cache/huggingface/hub/datasets--ravediamond--so101-bowls-policy-rollouts/snapshots/$REV
OUT=${OUT:-$HOME/scratch/WS-251/feat/$MODEL}
LOG=${LOG:-$REPO/journal/workstack/runs/WS-251/extract_$MODEL.log}
mkdir -p "$(dirname "$LOG")" "$OUT"
flock -w 7200 ~/scratch/gpu.lock timeout -k 30 ${TOTAL:-14400} docker run --rm -i --runtime nvidia --memory 8g --memory-swap 8g \
  --ipc host -v "$HOME/.cache/huggingface:/root/.cache/huggingface" -v "$REPO:/work:ro" -v "$OUT:/out" -w /work \
  -e HF_HUB_OFFLINE=1 -e PYTHONUNBUFFERED=1 lerobot-jetson-wm:rc \
  bash -c 'python projects/foresight/extract_features.py --model '"$MODEL"' --data '"$SNAP"' --labels '"$SNAP"'/meta/rollout_labels.csv --out /out "$@"; rc=$?; chown -R '"$(id -u):$(id -g)"' /out; exit $rc' _ "$@" >>"$LOG" 2>&1
rc=$?; echo "$(date +%F\ %T) exit $rc" >>"$LOG"; exit $rc
