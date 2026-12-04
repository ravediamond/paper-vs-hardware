#!/usr/bin/env bash
# WS-251 full run on the 69 rollouts: DINOv3 and V-JEPA 2 features (resumable), then score.py on lewm / vjepa2 / dinov3.
# LeWM latents: WS-196 strict-load W1 extraction (z_clean), W1 d0336db6, rollouts bad1c8ea (projects/optta/PROTOCOL.md lines 25-29).
set -uo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd); cd "$REPO"
F=$HOME/scratch/WS-251/feat; LEWM=${LEWM:-$HOME/scratch/WS-196/h3_lat}
ID=$(python3 scripts/cc/ledger.py start --ws WS-251 --out projects/foresight/results -- bash projects/foresight/run_all.sh projects/foresight/score.py projects/foresight/extract_features.py)
rc=0
projects/foresight/run_extract.sh dinov3 || rc=$?
[ $rc -eq 0 ] && { projects/foresight/run_extract.sh vjepa2 || rc=$?; }
[ $rc -eq 0 ] && { scripts/memcap.sh -m 6G ~/venvs/optta/bin/python projects/foresight/score.py --folds projects/foresight/folds.json \
  --feat lewm=$LEWM vjepa2=$F/vjepa2 dinov3=$F/dinov3 --out projects/foresight/results/scores.json || rc=$?; }
python3 scripts/cc/ledger.py end --ws WS-251 --id "$ID" --rc $rc
echo "$(date +%F\ %T) RUN_ALL exit $rc"
