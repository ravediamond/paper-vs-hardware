#!/usr/bin/env bash
# WS-251 ArmnetBench scoring on the Orin: same head, folds rule and statistics as the 69-rollout run (score.py --set armnetbench).
#   projects/foresight/run_armnet_score.sh   -> projects/foresight/results/armnet_scores.json
set -uo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd); F=$HOME/scratch/WS-251/armnet
LOG=${LOG:-$REPO/journal/workstack/runs/WS-251/armnet_score.log}
cd "$REPO"
flock -w 7200 ~/scratch/gpu.lock "$REPO"/scripts/memcap.sh -m 10G ~/venvs/optta/bin/python projects/foresight/score.py --set armnetbench \
  --folds projects/foresight/folds.json --feat lewm="$F/lewm" dinov3="$F/dinov3" --out projects/foresight/results/armnet_scores.json "$@" >>"$LOG" 2>&1
rc=$?; echo "$(date +%F\ %T) exit $rc" >>"$LOG"; exit $rc
