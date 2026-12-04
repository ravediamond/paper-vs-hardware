# Reproduce

Split: index split, episodes 0 to 171 / 172 to 181 ([SPLITS.md](../../SPLITS.md)); the baseline `smolvla-so101-bowls-020000` was trained on all 182 episodes, so its number is in-sample.

## L0: check the numbers (seconds, CPU)

```bash
python3 -I l0_check.py
```
Standard library only; it runs `scripts/eval_stats.py` on the six run files and the SmolVLA reference (1,000 episode
resamples, seed 0) in a temporary directory and compares all 12 numbers of `expected/a1_a2.json` to 1e-12 (the file is
reproduced bit for bit). It also checks the A1 and A2 ratios and the parameter count (80,248,198 in `expected/runs/full_s0/run.json`).
Expected: every line `ok`, last line `L0 PASS`.

## L1: rerun the analysis, then the training

Analysis: the command in `README.md` (numpy, under a second).

Training (6 runs: future-loss weight 1 and 0, seeds 0 to 2, 20,000 steps): dataset `ravediamond/so101_bowls_all_trimmed` @
`4e5c6fda8dc5ce2252214bc086181d3df8b594b0`, decoded with `../2026-11-11-paper-vs-hardware-gawm/scripts/prepare.py`; V-JEPA 2 code
`facebookresearch/vjepa2` @ `204698b45b3712590f06245fbfba32d3be539812`, weights `vjepa2_1_vitl_dist_vitG_384.pt`; a 24 GB GPU.
`bash scripts/remote_run.sh setup` builds the feature store (stride 2, 61,462 frames, 2,734 s per `expected/store.json`), then the runs; one run took
8,211 s (`expected/runs/full_s0/train_log.jsonl`, last line). A retraining gives different per-episode MAE; the claim is the A1 and A2 ratios and their intervals in
`expected/a1_a2.json`.

## L2

Not run: the Orin latency timer (`scripts/bench_orin.py`, bar A3) and the arm trials (A4) were not done.
