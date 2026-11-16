# RESULT: WS-247 Jetson-PI / EagleVLA-Edge vs vla.cpp, pi0.5 on the Orin NX 16 GB Super

Run 2026-11-15 03:00 to 03:35 Paris, all rows with `ws power` = profile MAXN_SUPER, window open (`runs/WS-247/power_eagle_default.txt`, `power_eagle_persistent.txt`, `power_vlacpp.txt`).
Protocol: `projects/jetson-pi/PROTOCOL.md` (frozen at 77034e04, unchanged). EagleVLA-Edge commit 619e92e, vla.cpp commit f7e0f7f.

| row | median per chunk | p95 | 1/median | peak host RSS | file |
|---|---|---|---|---|---|
| vla.cpp pi0.5 (vla-bench, 2 views 224x224, 20 warm-ups, 50 reps) | 743.0 ms | not reported (p90 744.2 ms) | 1.35 Hz | 499 MB (weights 5.05 GiB resident on the GPU) | `runs/WS-247/vlacpp_bench.log`, `vlacpp_peak.log` |
| EagleVLA-Edge pi0.5, server total_ms, default | 569.2 ms | 574.3 ms | 1.76 Hz | 6034 MB | `runs/WS-247/eagle_default.json` |
| EagleVLA-Edge pi0.5, server total_ms, persistent graph + unroll 10 | 594.6 ms | 599.1 ms | 1.68 Hz | 6041 MB | `runs/WS-247/eagle_persistent.json` |
| EagleVLA-Edge, client wall clock (reset, 2 PNG loads, state, infer), default | 1313.4 ms | 1343.5 ms | 0.76 Hz | same run | `runs/WS-247/eagle_default.json` |
| naive PyTorch pi0.5 | not run | | | | blocked, see below |

Eagle rows: 20 warm-ups, then 50 frame pairs (25 val episodes of the bowls split, 2 frames each, `projects/jetson-pi/extract_frames.py`).

## Bars
| bar | value | verdict |
|---|---|---|
| E1: >= 3x control frequency vs vla.cpp, control frequency = 1/latency per chunk | 743.0 / 569.2 = 1.31x (default), 743.0 / 594.6 = 1.25x (persistent) | fail on per-chunk latency |
| E1 under the paper's reaction-time definition (97.1 ms, `PAPER_FACTS.md`) | needs the VLM/action-expert schedule, not run | not proven here |
| E2: SmolVLA in vla.cpp 238 ms vs EagleVLA pi0.5 per chunk | 238 ms vs 569.2 ms | SmolVLA faster, 2.39x |

## Deviations (numbered, none changes a bar)
1. The protocol does not name the held-out split; the 25 val episodes of `projects/vla-jepa-world-model/wm_train/split.json` on `so101_bowls_all_trimmed` were used for the Eagle row. Robot state is the 6-dim state zero-padded to 32; latency does not depend on its values.
2. The vla.cpp row uses vla-bench's synthetic inputs (2 views 224x224, 16 tokens), not the 50 frame pairs, and reports p90 not p95; `vla-bench` has no p95. Its checkpoint is the LIBERO pi0.5 (chunk 50, bf16 matmul weights); the Eagle GGUF is a different conversion (action rows 10x32), so the rows are not the same chunk length.
3. Peak RAM is host VmHWM of the process; on the Orin the GPU weights share DRAM and are not in that figure for vla.cpp, so the two RSS values are not comparable.
4. Naive PyTorch row not run: `~/torch-build-venv` has lerobot but no `transformers`, no pip, and a broken torchvision (`operator torchvision::nms does not exist`); building a working env is outside this item. The 14.5 GB `lerobot/pi05_base` weights were not downloaded.
5. Persistent graph + unroll was slower than default here (594.6 vs 569.2 ms); the paper reports the opposite. No explanation tested.
6. Part E step 3 (what share of the speed-up is behaviour change): taken from the paper only, `PAPER_FACTS.md` (scheduling about 28 %, latency about 72 %, log-share derived from Table 4); not measured here. Step 4 (LIBERO parity, `go vast WS-247`) not run, no go.

Caveat: demo-based timing says nothing about initiation failures; no success claim is made.
