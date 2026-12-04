# Reproduce

Split: not stated in this folder ([SPLITS.md](../../SPLITS.md)); the 469 episodes are the 69 policy rollouts of `ravediamond/so101-bowls-policy-rollouts` plus a 400-episode ArmnetBench sample balanced 50 / 50 by outcome, no training.

## L0: check the numbers (seconds, CPU)

```bash
python3 -I l0_check.py
```
Needs numpy and pandas. It reruns `scripts/analyze.py` on the 469 judge scores in `data/<judge>/<judge>_scores.csv` (balanced accuracy, AUROC, elapsed-time baseline,
paired episode bootstrap with 10,000 resamples, seed 0, McNemar) and checks that the three result tables equal those of `expected/RESULT.md` line for line, then that every
number of `expected/summary.json` is in the pooled table. Expected: every line `ok`, last line `L0 PASS`. The scores are read: re-scoring needs the judges.

## L1: rerun the judges

A GPU with at least 24 GB (the published run used a rented one; the 4B judge was rerun alone after the time limit, `PROTOCOL.md` D5). `scripts/remote.sh` is the
launcher as it ran: it downloads the datasets at the pinned revisions, builds the manifest (`scripts/build_manifest.py`, sample list `scripts/armnet_sample400.csv`) and runs
`scripts/judge.py` for `Qwen/Qwen3-VL-8B-Instruct`, `teetone/RoboReward-8B` (on the boxes of the Qwen run) and `Qwen/Qwen3-VL-4B-Instruct`; then `python3 -I scripts/analyze.py <out dir> out/RESULT.md`.
Revisions: ArmnetBench `armnet/armnetbench_v01_lerobot_so101` @ `1db69c82b589c7172ee31a6b8f7ef58d1fc2c663`, rollouts @ `bad1c8ea363789f5f55f9098e775f7361a0f019f`
(from `data/FACTS.json` of the research repository). The model revisions are not pinned in the script (it takes the head of each model repository). Not run on the Orin (class SKIP, 16 GB).
Tolerance: a rerun's scores differ in the last digits; the bars read on balanced accuracy and its paired interval.

## L2

Not applicable: offline only.
