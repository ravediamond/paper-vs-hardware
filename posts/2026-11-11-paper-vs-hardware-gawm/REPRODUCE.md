# Reproduce

Split: index split, episodes 0 to 171 / 172 to 181 ([SPLITS.md](../../SPLITS.md)); the 10 held-out episodes share their layouts with the training episodes.

## L0: check the numbers (seconds, CPU)

```bash
python3 -I l0_check.py
```
Needs numpy. Expected: every line `ok`, last line `L0 PASS`. It recomputes from the 12 `expected/runs/*/heldout_l1.json`
files the three-seed means, the identity null, the paired differences, the B1 and B2 bootstrap intervals (2,000 episode
resamples, seed 0) and compares them with `expected/analysis.json` to 1e-9. The Orin latency (`expected/latency.json`) is read, not recomputed.

## L1: rerun the analysis, then the training

Analysis (CPU, under a minute): `python3 -I scripts/analyse.py` rewrites `expected/analysis.json` from the 12 run files.

Training (12 runs: 2 models x 2 splits x 3 seeds, 20,000 steps, batch 32): dataset `ravediamond/so101_bowls_all_trimmed` @
`4e5c6fda8dc5ce2252214bc086181d3df8b594b0`, authors' model code `gaoxiang12/ga-wm` @ `662e6d5c81194248156d139089716f3addcbc7ca`, DINOv3 ViT-S/16
encoder, a 24 GB GPU (the published runs used an RTX 3090 on vast.ai). `bash scripts/remote_run.sh setup`, then `bash scripts/remote_run.sh runs`;
the layout of `/root/g` is at the top of the script. Wall-clock is not recorded in the run files; the protocol's estimate was about 5 h. Tolerance: a rerun is a new
training run, so its per-episode L1 will differ; the post's claim is the sign and interval of the paired difference (`expected/analysis.json`).

Orin latency: `scripts/latency.py` at MAXN_SUPER with `jetson_clocks`, 200 chunk queries, batch 1 (the model has random core weights in the precision it was trained in).

## L2

Not run: the arm trials against SmolVLA (bar B4) were not done.
