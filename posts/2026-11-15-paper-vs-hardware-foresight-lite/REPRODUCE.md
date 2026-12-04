# Reproduce

Split: not stated in this folder ([SPLITS.md](../../SPLITS.md)); leave-one-policy-out folds over the 69 policy rollouts (`scripts/folds.json`), and the 2,099 ArmnetBench rollouts as a second set.

## L0: check the numbers (about a minute, CPU)

```bash
python3 -I l0_check.py
```
Needs numpy. It recomputes from the per-episode scores (`data/rollout_scores.json` for the 69 rollouts, `expected/armnet_scores.json` for the 2,099) the AUROC of each head and of elapsed time, the
paired episode bootstrap intervals (10,000 resamples, seed 0), the balanced accuracy and false-alarm rates at the conformal threshold, the differences to elapsed time (I3) and V-JEPA 2 minus LeWM (I1), and compares each to the
published value at 1e-12. Expected: every line `ok`, last line `L0 PASS`. The per-episode scores and alarms are read from the rows.

## L1: retrain the heads and rescore

`scripts/score.py` trains the per-step MLP head (300 epochs, leave-one-policy-out) on stored features and writes the rows: `python3 scripts/score.py --folds scripts/folds.json --feat lewm=<dir> vjepa2=<dir> dinov3=<dir> --out out/scores.json`
(a GPU, minutes for the 69 rollouts). The features come from `scripts/extract_features.py` (V-JEPA 2 `facebook/vjepa2-vitl-fpc64-256`, DINOv3 `facebook/dinov3-vits16-pretrain-lvd1689m`) and the W1 latents of the optta H3 extraction
(`../2026-11-12-paper-vs-hardware-optta/scripts/run_h3_extract.sh`); the ArmnetBench set is streamed by `scripts/armnet_stream.py` (`armnet/armnetbench_v01_lerobot_so101` @ `1db69c82b589c7172ee31a6b8f7ef58d1fc2c663`, never downloaded whole).
Rollouts: `ravediamond/so101-bowls-policy-rollouts` @ `bad1c8ea363789f5f55f9098e775f7361a0f019f`. `extract_features.py` and `armnet_stream.py` import the research repository's `src/` package
(not published). Tolerance: a retrained head differs in its scores; the claim is each AUROC inside the published interval and the I1 and I3 readings.

## L2

Not applicable: offline only.
