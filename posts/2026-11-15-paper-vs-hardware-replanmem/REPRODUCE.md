# Reproduce

Split: index split, episodes 0 to 171 / 172 to 181 ([SPLITS.md](../../SPLITS.md)); the baseline `smolvla_iter0` was trained on all 182 episodes, so the 10 held-out episodes are in-sample for it.

## L0: check the numbers (about a minute, CPU)

```bash
python3 -I l0_check.py
```
Needs numpy and scipy (`rankdata`). It reruns `scripts/score.py` on the stored chunks of the 10 episodes (`data/chunks/ep172.npz` to `ep181.npz`, 3.9 MB, with the dataset's `meta/stats.json` at the pinned revision) and compares all 209 values of
`expected/result_full.json` (pooled frame-level AUC of the chunk-disagreement score, the frame-difference, elapsed-time and random baselines, 2,000 episode resamples, seed 0, four configurations H1 and H4 at K = 8 and 50) with the recomputation; the
file is reproduced bit for bit. `expected/summary.json` is checked against it. Expected: every line `ok`, last line `L0 PASS`.

## L1: regenerate the chunks

Orin NX 16 GB (the logged replay of the 10 episodes took 3,985 s), checkpoint `ravediamond/smolvla_2026-09-24_14-34-40` @ `c1d76f627a559f488d9b043d20036171b3cca604`, dataset
`ravediamond/so101_bowls_all_trimmed` @ `4e5c6fda8dc5ce2252214bc086181d3df8b594b0`, in the LeRobot container:

```bash
python scripts/replay.py --ckpt <checkpoint dir> --root <dataset dir> --k 1 --out out/chunks
python3 -I scripts/score.py --in out/chunks --stats <dataset dir>/meta/stats.json --out out/result.json
```
Tolerance: GPU chunks differ in the last digits; accept each AUC inside the published interval and the G1 reading (point estimate 0.725 below the 0.85 bar).

## L2

Not applicable: offline only; open-loop disagreement is not a success proxy.
