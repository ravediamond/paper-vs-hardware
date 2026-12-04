#!/usr/bin/env bash
# WS-245 remote driver on the vast instance (/root/fb), started detached by scripts/vast_failbench.sh. Modes: setup | run
set -uo pipefail
W=/root/fb; cd $W; export HF_HOME=/root/hf HF_HUB_ENABLE_HF_TRANSFER=0 HF_HUB_DISABLE_XET=1
log() { echo "$(date -Is) $*"; }
[ -f only.env ] && . ./only.env; export MODELS
RR=ravediamond/so101-bowls-policy-rollouts; RRV=$(python3 -c "import json;print(json.load(open('facts.json'))['rollouts']['revision'])")
AN=armnet/armnetbench_v01_lerobot_so101; ANV=$(python3 -c "import json;print(json.load(open('facts.json'))['armnetbench']['revision'])")
case "${1:?mode}" in
setup)
  pip install -q "transformers>=4.57" accelerate huggingface_hub pandas pyarrow pillow imageio-ffmpeg "brotli>=1.2" zstandard 2>&1 | tail -2
  python3 - <<'P'
import json, pandas as pd
from huggingface_hub import snapshot_download as sd
f = json.load(open("facts.json"))
r = sd("ravediamond/so101-bowls-policy-rollouts", repo_type="dataset", revision=f["rollouts"]["revision"])
a = sd("armnet/armnetbench_v01_lerobot_so101", repo_type="dataset", revision=f["armnetbench"]["revision"], allow_patterns=["meta/*"])
s = pd.read_csv("armnet_sample400.csv"); pats = set()
for v in ("top", "wrist"):
    for c, i in s[[f"videos/observation.images.{v}/chunk_index", f"videos/observation.images.{v}/file_index"]].drop_duplicates().itertuples(index=False):
        pats.add(f"videos/observation.images.{v}/chunk-{int(c):03d}/file-{int(i):03d}.mp4")
print("armnet video files", len(pats), flush=True)
sd("armnet/armnetbench_v01_lerobot_so101", repo_type="dataset", revision=f["armnetbench"]["revision"], allow_patterns=sorted(pats), max_workers=16)
open("roots.env", "w").write(f"RROOT={r}\nAROOT={a}\n")
import os
for m in (os.environ.get("MODELS") or "Qwen/Qwen3-VL-8B-Instruct teetone/RoboReward-8B Qwen/Qwen3-VL-4B-Instruct").split(): sd(m, max_workers=8)
P
  . ./roots.env; python3 build_manifest.py $RROOT $AROOT armnet_sample400.csv manifest.csv
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; df -h /root | tail -1; log "setup done" ;;
run)
  . ./roots.env; V="rollouts=$RROOT,armnetbench=$AROOT"
  J() { python3 judge.py --manifest manifest.csv --videos "$V" "$@"; }
  if [ -z "${ONLY:-}" ] && [ ! -e out/check/done.json ]; then
    J --model Qwen/Qwen3-VL-8B-Instruct --tag check --out out/check --limit 2 || { log "check failed"; exit 7; }
  fi
  [ -e out/q8b/done.json ] || { [ -n "${ONLY:-}" ] && [ "$ONLY" != q8b ]; } || J --model Qwen/Qwen3-VL-8B-Instruct --tag q8b  --out out/q8b  || exit 1
  [ -e out/rr8b/done.json ] || { [ -n "${ONLY:-}" ] && [ "$ONLY" != rr8b ]; } || J --model teetone/RoboReward-8B       --tag rr8b --out out/rr8b --boxes-from out/q8b/q8b_boxes.json || exit 1
  [ -e out/q4b/done.json ] || { [ -n "${ONLY:-}" ] && [ "$ONLY" != q4b ]; } || J --model Qwen/Qwen3-VL-4B-Instruct   --tag q4b  --out out/q4b  || exit 1
  log "all done" ;;
esac
