#!/usr/bin/env bash
# detached driver: checks -> latency (ws power line per row) -> evals. Logs to runs/WS-281/.
cd ~/workspace/road-to-robotics; D=paper-vs-hardware/latency-budget; L=runs/WS-281
P="scripts/docker_py.sh -i 0.7 -m 8g -v $HOME/scratch/WS-281/site:/site -e PYTHONPATH=/site --"
[ -f $D/results/check_run.json ] || $P $D/checks.py > $L/checks.log 2>&1 || { echo CHECKS_FAIL > $L/STATE; exit 1; }
python3 - <<'P' || { echo CHECKS_FAIL > $L/STATE; exit 1; }
import json;r=json.load(open('paper-vs-hardware/latency-budget/results/check_run.json'));assert all(v['deterministic'] for v in r.values()),r
P
for row in R10 R25 R100; do
  [ -f $D/results/latency_$row.json ] && continue
  python3 scripts/ws.py power >> $D/results/power_lines.txt; echo "^ before latency $row" >> $D/results/power_lines.txt
  $P $D/latency.py $row >> $L/latency.log 2>&1
  python3 scripts/ws.py power >> $D/results/power_lines.txt; echo "^ after latency $row" >> $D/results/power_lines.txt
done
$P $D/run_eval.py R100 frozen >> $L/eval.log 2>&1
$P $D/sanity.py >> $L/eval.log 2>&1 || { echo BLOCKED_SANITY > $L/STATE; exit 1; }
for rc in "R10 frozen" "R25 frozen" "R10 real" "R25 real" "R100 real"; do $P $D/run_eval.py $rc >> $L/eval.log 2>&1; done
echo DONE_CORE > $L/STATE
