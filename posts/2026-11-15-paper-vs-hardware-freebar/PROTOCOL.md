# PROTOCOL: WS-253 FreeBar (2610.14997), part K

Frozen before any number. Written in WS-242 on 2026-11-12. Status: (proposed 2026-11-12, research report); becomes "(owner 2026-MM-DD)" on `go WS-242`.
Source of every bar: journal/prompts/2026-11-12_offline_sprint.md, Part K. A bar not confirmed by the owner is not a bar.
Tested offline only: no arm, no teleop, no new recording. Cap $6 (optional Kinetix). Timing window: maxn.

## 1. Question
Is FreeBar's per-chunk latency at least 30 % below RTC on the Orin, with fewer seam jumps than naive async?

## 2. Data
G13b setup (EXPERIMENTS row 92), WS-028 seam metric, `smolvla_iter0`, 20 bowls episodes, simulated delay d as G13b. Pinned revisions come from data/FACTS.json (keys above) and are copied here by the run step before scoring.
Standing caveat printed in RESULT: demo-based validation cannot see initiation failures (journal/papers/offline-sprint-2026-11/CANDIDATES.md), so open-loop error is never written as a success proxy.

## 3. Metric and statistics
Unit of resampling: episode (seam jump ratio, angle at seam, paired bootstrap); chunk latency. Statistics as the rig does it: episode-level bootstrap, 2,000 resamples, seed 0; AUROC with its CI; balanced accuracy; Wilson for proportions; identity / length null always reported (elapsed time is a strong failure baseline on this rig, WS-085) [prompt, Shared facts].
Paper values (equations with page numbers, reported numbers, prompt recipes) are extracted by the `reader` subagent from the library PDF, re-checked row by row, and written to projects/freebar/PAPER_FACTS.md before scoring; this fills the method, it changes no bar.

## 4. Baselines
Identity / length null and elapsed time always reported, same-set comparisons only. Part baselines are in the part text in section 5.

## 5. Part text and bars (verbatim from the prompt)
## Part K: WS-253 · FreeBar (2610.14997): lower chunk latency than RTC on the Orin, fewer seam jumps?

Slug `freebar`. `window: maxn` for timing. Start from G13b's setup (row 92) and post WS-028's seam metric (jump ratio,
angle at the seam). SmolVLA `smolvla_iter0`, 20 bowls episodes as G13b, simulated delay d as G13b. Compare naive async,
RTC guidance, prefix overwrite (WS-028), FreeBar (authors' code if it runs with SmolVLA, else our implementation of
their closed form, said so). Optional `go vast WS-253` (cap $6): Kinetix success gap, the paper's sim benchmark.

**Bars.** K1: ≥ 30 % lower per-chunk latency than RTC on the Orin. K2: seam jump below naive async (paired CI). K3 (rig
line): FreeBar vs the 0.4 ms prefix overwrite from WS-028, as plain numbers.

## 5b. Bars alone (proposed 2026-11-12, research report)
**Bars.** K1: ≥ 30 % lower per-chunk latency than RTC on the Orin. K2: seam jump below naive async (paired CI). K3 (rig
line): FreeBar vs the 0.4 ms prefix overwrite from WS-028, as plain numbers.
Each bar is pass / fail / not proven; the claim is "not tested here" where the part text says so.

## 6. Checks before numbers
Two episodes through the full pipeline with shapes printed; one hand-computed example per metric (projects/offline-sprint/kit tests); G13b numbers reproduced for naive async and RTC within their own CIs before FreeBar is run. Shared facts (counts, revisions) printed by command from data/FACTS.json in the same turn.

## 7. Deviations
(empty; each later entry is numbered, dated and carries its reason)

## 7b. Open fields the prompt leaves to the protocol (owner fills or confirms at `go WS-242`; the worker invents no value)
none
Readback (protocol-readback agent, 2026-11-12) found further undefined points in this part; they are listed in journal/papers/offline-sprint-2026-11/BARS.md, section Readback ambiguities, and none is resolved by the worker.

## 8. Exploratory
Anything chosen after seeing data is labelled exploratory in RESULT. Nothing is exploratory at freeze.
