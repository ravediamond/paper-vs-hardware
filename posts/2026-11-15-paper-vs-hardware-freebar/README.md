# FreeBar (arXiv 2610.14997) on an Orin NX, SmolVLA

Numbers behind the post `2026-11-15-paper-vs-hardware-freebar` on the Shisso site.
`expected/summary.json` holds the bars K1 (latency against exact RTC) and K2 (seam jump against naive async); `expected/timing.json` the per-chunk timing at MAXN_SUPER;
`tables.md` the tables; `PROTOCOL.md` the frozen protocol (commit 77034e04 in the work repo). `scripts/` holds my FreeBar implementation (`run_freebar.py`), the analysis and the test.
Policy `ravediamond/smolvla_2026-09-24_14-34-40` at c1d76f6, 20 episodes, delays 8, 12, 20, episode bootstrap with 2,000 resamples and seed 0.
GPU cost: $0 (Orin NX only). Attempts: one timing run and one study run counted in the notes.
Offline only: no arm, and open-loop seam error is not a success proxy.


Split: none; uses the policy-rollout dataset, not the demonstrations ([SPLITS.md](../../SPLITS.md))