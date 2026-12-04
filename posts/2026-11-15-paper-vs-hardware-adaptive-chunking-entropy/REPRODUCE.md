# Reproduce

Split: index split, episodes 0 to 171 / 172 to 181 ([SPLITS.md](../../SPLITS.md)); the checkpoint was trained on all 182 episodes, so the 10 held-out episodes are in-sample for it.

## L0: check the numbers (seconds to a minute, CPU)

```bash
python3 -I l0_check.py
```
Needs numpy. It reruns `scripts/analyze.py` on `data/entropy_error.npz` (the per-chunk entropy and L1 error of the 68 chunks, 33 KB, produced by L1) in a temporary
directory (partial Spearman, 10,000 episode resamples, seed 0, about 25 s) and compares the result with `expected/summary.json` to 1e-12; the file is reproduced bit for bit. It also checks the values the
`expected/README.md` table states. Expected: every line `ok`, last line `L0 PASS`.

## L1: rerun the measurement

Orin NX 16 GB (the logged run: 68 chunks in 79 s), checkpoint `ravediamond/smolvla_2026-09-24_14-34-40` @ `c1d76f627a559f488d9b043d20036171b3cca604`, dataset
`ravediamond/so101_bowls_all_trimmed` @ `4e5c6fda8dc5ce2252214bc086181d3df8b594b0`, episodes 172 to 181, in the LeRobot container:

```bash
python scripts/entropy_error.py --ckpt <checkpoint dir> --root <dataset dir> --out out/entropy_error.npz
python3 -I scripts/analyze.py out/entropy_error.npz out/result.json
```
Tolerance: the entropy comes from a GPU forward pass, so a rerun may differ in the last digits; accept the partial Spearman inside the published interval [-0.016, 0.111]
and the verdict (H1 fail, bar: point at least 0.3 with the interval above 0).

## L2

Not applicable: the success-rate claim is not tested (needs the arm).
