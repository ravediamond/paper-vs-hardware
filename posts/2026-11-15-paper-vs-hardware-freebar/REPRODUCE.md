# Reproduce

Split: none; the study uses the 20 episodes of the G13b gate (`ravediamond/so101_bowls_all`, the same list as the PACT folder), not a held-out split ([SPLITS.md](../../SPLITS.md)).

## L0: check the numbers (seconds, CPU)

```bash
python3 -I l0_check.py
```
Needs numpy. It reruns `scripts/analyze.py` on the per-boundary rows of the study (`data/study/rows.jsonl`, 20 episodes, 254 boundaries per cell, delays 8, 12 and 20) and the timing file
`expected/timing.json`, and compares all 452 values of `expected/summary.json` and the tables of `tables.md` with the recomputation (episode bootstrap, 2,000 resamples, seed 0). Expected: every line `ok`, last line `L0 PASS`.

## L1: rerun the study

Orin NX 16 GB at MAXN_SUPER with `jetson_clocks` for the timing (nothing else on the GPU), the public container `ghcr.io/ravediamond/lerobot-jetson:public`, policy `ravediamond/smolvla_2026-09-24_14-34-40` @ `c1d76f6`,
dataset `ravediamond/so101_bowls_all`. `scripts/run_freebar.py` imports `run_g13b_rtc_offline.py` and `so101_harness` from the PACT folder (`../2026-10-30-paper-vs-hardware-pact/scripts` and `src`):

```bash
python scripts/run_freebar.py --policy-path ravediamond/smolvla_2026-09-24_14-34-40 --revision c1d76f6 --repo-id ravediamond/so101_bowls_all --mode shapes --out out/shapes
python scripts/run_freebar.py --policy-path ravediamond/smolvla_2026-09-24_14-34-40 --revision c1d76f6 --repo-id ravediamond/so101_bowls_all --mode timing --out out/timing
python scripts/run_freebar.py --policy-path ravediamond/smolvla_2026-09-24_14-34-40 --revision c1d76f6 --repo-id ravediamond/so101_bowls_all --mode study --out out/study
python3 -I scripts/analyze.py out/study out/timing/timing.json out/results
```
Wall-clock: the study is the long step (PyTorch SmolVLA takes about 1.05 s per chunk, five methods, three delays, 254 boundaries); `data/study/meta.json` holds the run settings. Tolerance: the
jump ratios of naive and exact RTC inside the intervals of `scripts` G13b (`g13b_summary.json`, within 0.001); timings within 10 %.

## L2

Not applicable: offline only.
