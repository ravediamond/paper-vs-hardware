# Reproduce

Split: none; the Eagle rows use 50 frame pairs from the 25 validation episodes of `ravediamond/so101_bowls_all_trimmed`, latency does not depend on the frame values ([SPLITS.md](../../SPLITS.md)).

## L0: check the numbers (seconds, CPU)

```bash
python3 -I l0_check.py
```
Needs numpy. From the raw timing files in `data/` (`eagle_default.json`, `eagle_persistent.json`: 20 warm-ups and 50 timed frame pairs each; `vlacpp_bench.log`; the power-mode lines) it recomputes the server medians
(569.2 and 594.6 ms), the 95th percentiles, the client wall-clock median (1313.4 ms) and its 95th percentile, the E1 ratios (1.31 and 1.25), the E1 bar latency and the E2 ratio, and compares them to `expected/summary.json`
and `expected/RESULT.md`. The 238 ms of SmolVLA in vla.cpp is read from the summary (source: the horizon-depth folder). Expected: every line `ok`, last line `L0 PASS`.

## L1: rerun the timing

Orin NX 16 GB Super at MAXN_SUPER, nothing else on the GPU, about 35 min including the build. EagleVLA-Edge at commit `619e92e`, vla.cpp at commit `f7e0f7f`, both built on the Orin; the GGUFs
of pi0.5 for each (`PROTOCOL.md`). Frames: `python scripts/extract_frames.py` (needs pyarrow, av, the dataset), then
`python scripts/time_eagle.py <server binary> <model.gguf> <mmproj.gguf> <frames dir> out/eagle_default.json [1 for persistent graph]`, and `vla-bench` for the vla.cpp row (50 repetitions, 20 warm-ups, two 224 x 224 views).
`time_eagle.py` imports `jetson_pi_foreground` from the EagleVLA-Edge repository's `python/` folder (edit the path at its top). Class for the cold check: SKIP (vla.cpp and EagleVLA-Edge builds and the pi0.5 GGUFs are not in the public container).
Tolerance: timings within 10 %.

## L2

Not applicable: offline timing only.
