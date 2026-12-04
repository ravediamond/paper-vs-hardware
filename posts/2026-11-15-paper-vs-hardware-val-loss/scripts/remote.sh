#!/usr/bin/env bash
# WS-243 remote driver (vast, /root/v): pi0.5 expert-only final checkpoints (step 6000) scored with score.py, stride 5, bf16, one model at a time (streaming).
# Modes: setup | run. Cells: 5 plain (so101ball_pi05expert_S*_seed0, pretrained_model) + 10 EMA (so101ball_pi05expertema_S*_seed{0,3}, pretrained_model_ema).
set -uo pipefail
W=/root/v; cd $W; export HF_HOME=/root/hf HF_HUB_ENABLE_HF_TRANSFER=0 HF_HUB_DISABLE_XET=1 PYTHONUNBUFFERED=1
log() { echo "$(date -Is) $*"; }
PY=/root/venv/bin/python
case "${1:?mode}" in
setup)
  (apt-get update -qq && apt-get install -y -qq ffmpeg libgl1 > /dev/null 2>&1) || true
  pip install -q uv 2>&1 | tail -1; uv venv /root/venv --python 3.12 -q
  uv pip install -q --python $PY "lerobot[pi,dataset]==0.7.0" "transformers==5.22.2" 2>&1 | tail -3
  $PY -c "import torch,transformers,lerobot;print('torch',torch.__version__,'tf',transformers.__version__,'cuda',torch.cuda.is_available())"
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; df -h /root | tail -1
  mkdir -p /root/s /root/v/runs/WS-243; ln -sfn /root/v /r
  $PY -c "import lerobot.policies.pi05 as m;from lerobot.datasets.lerobot_dataset import LeRobotDataset;from lerobot.datasets.factory import resolve_delta_timestamps;print('pi05 + dataset import ok')"
  log "setup done" ;;
run)
  mkdir -p /root/s runs/WS-243 out; ln -sfn /root/v /r
  CELLS=""
  for b in 012 025 050 100 200; do CELLS="$CELLS plain:S${b}_seed0"; done
  for b in 012 025 050 100 200; do for s in 0 3; do CELLS="$CELLS ema:S${b}_seed$s"; done; done
  for c in $CELLS; do
    k=${c%%:*}; t=${c#*:}
    if [ $k = plain ]; then repo=fysical/so101ball_pi05expert_$t; sub=pretrained_model; n=pi05_plain_$t
    else repo=fysical/so101ball_pi05expertema_$t; sub=pretrained_model_ema; n=pi05_ema_$t; fi
    [ -e out/$n/done.json ] && continue
    log "scoring $n"; mkdir -p out/$n
    STRIDE=5 BF16=1 SUBDIR=$sub $PY score.py out/$n/err.csv 6000 50 1 $repo > out/$n.log 2>&1 || { tail -n 30 out/$n.log; log "FAILED $n"; exit 1; }
    echo "{\"cell\":\"$n\",\"repo\":\"$repo\",\"subdir\":\"$sub\"}" > out/$n/done.json
  done
  log "all cells done" ;;
esac
