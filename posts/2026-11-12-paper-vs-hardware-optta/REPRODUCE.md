# Reproduce

Split: layout split, 157 train / 25 val ([SPLITS.md](../../SPLITS.md)); H3 scores the 69 recorded policy rollouts (44 success, 25 failure).

## L0: check the numbers (seconds, CPU)

```bash
python3 -I l0_check.py
```
Needs numpy. It runs `scripts/aggregate.py` on the 11 per-run files in `expected/h2/` (seed-paired bootstrap, 2,000 resamples, seed 0) and
compares every number of `expected/summary.json` (H1 ms per replan, H2 success and intervals), which is reproduced bit for bit. The H3 false-alarm rates and the H4
adaptation times (`expected/h3.json`, `h4.json`, `h4_maxn.json`) are read: the per-rollout scores of H3 are not in `expected/`.
Expected: every line `ok`, last line `L0 PASS`.

## L1: rerun the experiments

- H1 and H2 (PushT, 9 + 2 runs of 50 start-goal pairs): about 14 h on the Orin NX at 25 W, so not a short L1. One run:
  `python3 scripts/optta_pusht.py --method {frozen|adajepa|optta|pess|optta30} --seed {0|1|2} --n 50 --out out/h2_<method>_s<seed>.json`; `scripts/run_h2.sh`
  is the detached driver as it ran (it points at the research repository's layout: edit the paths at its top). It needs the LeWM model code (`lucas-maes/le-wm` @
  `8edfeb336732b5f3ce7b8b210d0ba370a09e2cac`), `galilai-group/stable-worldmodel` @ `21446f1ede6d5284e981bd7b47f432b994e6d812` and the checkpoint
  `quentinll/lewm-pusht` @ `22b330c28c27ead4bfd1888615af1340e3fe9052`. The world-model environment image is not published (see `rig/REPRODUCIBILITY.md`).
- H3 and H4: `scripts/run_h3_extract.sh`, `extract_w1_h3.py`, `tta_w1.py` with the W1 checkpoint and the rollouts dataset
  `ravediamond/so101-bowls-policy-rollouts` @ `bad1c8ea363789f5f55f9098e775f7361a0f019f`; the latents need the Orin and the world-model environment (minutes).

Tolerance: success rates are 50 episodes per seed with the intervals in `expected/summary.json`; a rerun matches if its mean lies inside the published interval; timings within 10 %.

## L2

Not applicable: no arm step.
