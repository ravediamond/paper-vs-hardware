# Reproduce

Split: not stated in this folder ([SPLITS.md](../../SPLITS.md)); the 69 recorded policy rollouts (44 success, 25 failure) are the unit, there is no train / validation split.

## L0: check the numbers (seconds, CPU)

```bash
python3 -I l0_check.py
```
Needs numpy. Expected: every line `ok`, last line `L0 PASS`. From `data/curewm_rows.json` (one row per scored anchor: the distance of the world model's and of the copy-last-frame prediction to the
success future and to the failure future, plus the 44 nearest-neighbour distances of the successes) it recomputes the matching threshold (7.469), the matched and unmatched counts
(10 and 15), the 204 anchor predictions, both Wilson intervals and both bootstrap intervals (2,000 resamples, seed 0) and compares them to `expected/summary.json`. The distances themselves are read:
they need the W1 latents of the rollouts.

## L1: rerun the diagnostic

`scripts/run_curewm.py` reads the W1 latents (`z_clean`, actions, end, outcome) of the 69 rollouts, one `ep<NNN>.npz` each, written by `../2026-11-12-paper-vs-hardware-optta/scripts/run_h3_extract.sh` and
`extract_w1_h3.py`, and imports `tta_w1` from that folder and `wilson` from `scripts/metrics.py` (vendored here). Inputs: W1 `ravediamond/lewm-w2-so101-bowls` @ `d0336db6` (`w1/weights_final.pt`),
rollouts `ravediamond/so101-bowls-policy-rollouts` @ `bad1c8ea363789f5f55f9098e775f7361a0f019f`, in the world-model environment (not yet published, `rig/REPRODUCIBILITY.md`). The script's input folder
and its two `sys.path` lines are those of the research repository: edit them at the top of the file. Minutes on the Orin.
Tolerance: the optimism rate and its intervals inside the published ones (`expected/summary.json`).

## L2

Not applicable: the repair claim needs execution-verified counterfactuals on the arm and is not tested.
