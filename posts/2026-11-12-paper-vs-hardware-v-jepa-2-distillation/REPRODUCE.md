# Reproduce

Split: layout split, 157 train / 25 val ([SPLITS.md](../../SPLITS.md)); the beyond-state term is scored on the 25 validation episodes.

## L0: check the numbers (seconds, CPU)

```bash
python3 -I l0_check.py
```
Standard library only. Expected: every line `ok`, last line `L0 PASS`. It recomputes from `expected/b1.json` each paired difference from the two terms it
compares and checks it lies inside its interval, the B1 reading (D1 beats W1, does not beat the random-teacher student), the five-repetition medians and both
latency ratios of `expected/b2.json`, and the teacher term (1.6510) and the 0.0004 gap between the two rented GPUs from the README. The terms themselves are
read: the per-anchor predictions (`d1_preds.npz`, `rt_preds.npz`) are not published.

## L1: rerun the comparison, then the training

- Comparison: `scripts/d1_b1.py --d1 d1_preds.npz --rt rt_preds.npz --out out/b1.json` (numpy, seconds) needs the two prediction files, which stay on the Orin. Not reproducible from public files.
- Training (one student, 81,100 steps, 7,101 s on an RTX A4000): `scripts/d1_train.py` needs the frozen V-JEPA 2 ViT-L teacher, the dataset
  `ravediamond/so101-bowls-h264-224` (the 224 x 224 H.264 copy of `so101_bowls_all_trimmed` @ `4e5c6fda8dc5ce2252214bc086181d3df8b594b0`), and the W1 world-model code: `probe.py`, `g1b_range.py` and
  `eval_action_sensitivity.py` from `../2026-10-23-paper-vs-hardware-leworldmodel/scripts/` on `PYTHONPATH`, and the W1 model config `lewm_mv_so101.yaml` (set `WM_CONFIG_DIR`). The world-model environment is not yet published (see `rig/REPRODUCIBILITY.md`).
  `scripts/gap5_compare.py` and `scripts/id_probe.py` are vendored here (they were imported from the research repository's `jepa-distill-edge` and `wm_train` folders).
- Latency (B2): `scripts/d1_b2.py` on the Orin (transformers `ViTModel`, five repetitions), minutes.

Tolerance: terms and paired differences inside the published 95 % intervals in `expected/b1.json`; latency within 10 %.

## L2

Not applicable: no arm step.
