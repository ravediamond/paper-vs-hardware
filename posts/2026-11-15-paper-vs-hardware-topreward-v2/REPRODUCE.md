# Reproduce

Split: not stated in this folder ([SPLITS.md](../../SPLITS.md)); the unit is the 69 recorded policy rollouts (44 success, 25 failure), no training.

## L0: check the numbers (seconds, CPU)

```bash
python3 -I l0_check.py
```
Needs numpy, pandas and scipy. It reruns `scripts/f2.py` (AUROC of the 4B and 8B scores, elapsed-time baseline, paired bootstrap of the difference, 2,000 resamples, seed 0, mean VOC of the 4B) and `scripts/voc.py`
(mean and median VOC of the 8B on the 44 successes) on the stored per-prefix scores (`data/own_8b.jsonl`, `data/own_4b.jsonl`, with `data/rollout_labels.csv`) and compares every value of
`expected/f2.json` and `expected/voc_8b.json` (bit for bit) and of `expected/summary.json`. Expected: every line `ok`, last line `L0 PASS`.

## L1: rescore the rollouts

Orin NX 16 GB, bf16, 4B judge: 67 episodes in 1,099 s (16.1 s per episode, `data/` has the scores it wrote). `scripts/topreward_score.py --root <rollouts dataset> --view front_top_camera --labels data/rollout_labels.csv --model <Qwen3-VL-4B-Instruct dir> --out out/own_4b.jsonl`
in the LeRobot container (transformers 5.5.4 of `ghcr.io/ravediamond/lerobot-jetson:public`). The 8B scores were made on a rented GPU with `Qwen/Qwen3-VL-8B-Instruct` @ `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` (does not fit the Orin in bf16; class SKIP for that half).
Rollouts: `ravediamond/so101-bowls-policy-rollouts` @ `bad1c8ea363789f5f55f9098e775f7361a0f019f`. Then `python3 -I scripts/f2.py --s4 out/own_4b.jsonl --s8 data/own_8b.jsonl --labels data/rollout_labels.csv --out out/f2.json`.
Tolerance: a rerun's scores differ in the last digits; accept the 4B AUROC inside the published interval [0.686, 0.909].

## L2

Not applicable: offline only. The ArmnetBench half of F2 and F3 was not run (about 9 h).
