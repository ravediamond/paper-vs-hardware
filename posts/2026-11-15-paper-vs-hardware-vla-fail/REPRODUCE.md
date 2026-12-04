# Reproduce

Split: none; the unit is the 69 recorded policy rollouts, 22 successes calibrate the conformal threshold (seed 0) and the other 22 successes plus the 25 failures are scored ([SPLITS.md](../../SPLITS.md)).

## L0: check the numbers (about a minute, CPU)

```bash
python3 -I l0_check.py
```
Needs numpy and pandas. It reruns `scripts/score.py` on the 70 replay files in `data/roll` (7 MB: the stored action chunks, LLMD scores and joint states of each rollout; `data/rollout_labels.csv` and
`data/stall_calibration.json` are its other inputs) and compares every value of `expected/score.json` and `expected/summary.json` (AUROC and 10,000-resample intervals of the fused monitor, ACC alone, LLMD alone, the stall rule and elapsed time,
the conformal threshold, the false-alarm rate, the paired differences D2 and D3) with the recomputation; the file is reproduced bit for bit apart from the label file's path. It also checks the numbers the RESULT text states.
Expected: every line `ok`, last line `L0 PASS`. `python3 scripts/test_score.py` runs the hand-computed checks of the ACC, conformal threshold, stall rule and rank code.

## L1: replay the policy

Orin NX 16 GB, checkpoint `ravediamond/smolvla_2026-09-24_14-34-40` @ `c1d76f627a559f488d9b043d20036171b3cca604` replayed on the logged observations with a re-plan every 10 frames, the LLMD fit on every 10th frame of episodes 0 to 171 of
`ravediamond/so101_bowls_all_trimmed` @ `4e5c6fda8dc5ce2252214bc086181d3df8b594b0` (5,908 frames), rollouts `ravediamond/so101-bowls-policy-rollouts` @ `bad1c8ea363789f5f55f9098e775f7361a0f019f`, in the LeRobot container:

```bash
python scripts/replay.py --stage fit --out out/fit
python scripts/replay.py --stage roll --out out/roll
python3 -I scripts/score.py --roll out/roll --out out/score.json
```
`replay.py` reads the pinned revisions from `data/FACTS.json` of the research repository (not published): edit the two lines at its top with the revisions above. The LLMD fit file is 199 MB and is not published.
Tolerance: GPU chunks differ in the last digits; accept each AUROC inside the published interval and the verdict (D1 not reached).

## L2

Not applicable: offline only; the arm was never moved.
