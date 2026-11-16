# PROTOCOL: WS-247 Jetson-PI / EagleVLA-Edge (2607.12659), part E

Frozen before any number. Written in WS-242 on 2026-11-12. Status: (proposed 2026-11-12, research report); becomes "(owner 2026-MM-DD)" on `go WS-242`.
Source of every bar: journal/prompts/2026-11-12_offline_sprint.md, Part E. A bar not confirmed by the owner is not a bar.
Tested offline only: no arm, no teleop, no new recording. Cap $6 (optional LIBERO). Timing window: maxn.

## 1. Question
Is EagleVLA-Edge at least 3x faster in control frequency than vla.cpp for pi0.5 on the Orin NX 16 GB Super?

## 2. Data
50 frame pairs from the bowls held-out split (FACTS `so101_bowls_all_trimmed`), same instruction; vla.cpp SmolVLA 238 ms per chunk (EXPERIMENTS row 135). Pinned revisions come from data/FACTS.json (keys above) and are copied here by the run step before scoring.
Standing caveat printed in RESULT: demo-based validation cannot see initiation failures (journal/papers/offline-sprint-2026-11/CANDIDATES.md), so open-loop error is never written as a success proxy.

## 3. Metric and statistics
Unit of resampling: chunk (median / p95 latency after 20 warm-ups); control frequency as the paper defines it, quoted. Statistics as the rig does it: episode-level bootstrap, 2,000 resamples, seed 0; AUROC with its CI; balanced accuracy; Wilson for proportions; identity / length null always reported (elapsed time is a strong failure baseline on this rig, WS-085) [prompt, Shared facts].
Paper values (equations with page numbers, reported numbers, prompt recipes) are extracted by the `reader` subagent from the library PDF, re-checked row by row, and written to projects/jetson-pi/PAPER_FACTS.md before scoring; this fills the method, it changes no bar.

## 4. Baselines
Identity / length null and elapsed time always reported, same-set comparisons only. Part baselines are in the part text in section 5.

## 5. Part text and bars (verbatim from the prompt)
## Part E: WS-247 · Jetson-PI / EagleVLA-Edge (2607.12659): 6.19× control frequency vs vla.cpp on the Orin?

Slug `jetson-pi`. `window: maxn`. Fixed inputs: 50 frames pairs from the bowls held-out split, same instruction.

1. Build EagleVLA-Edge on JetPack (log every build fix; two failed attempts of the same fix = blocked with the error).
2. Run π0.5 three ways on the Orin NX 16 GB Super: naive PyTorch, vla.cpp as currently deployed, EagleVLA-Edge. Median /
   p95 latency per chunk after 20 warm-ups, effective control frequency as the paper defines it (quote it), peak RAM,
   power from `ws power`. If π0.5 does not fit in memory, record the failure as the result for that row.
3. Note which part of the speed-up comes from calling the action expert more often than the VLM (behaviour change, not
   only latency), from the paper's own breakdown.
4. Optional, only on `go vast WS-247` (cap $6): LIBERO success parity of EagleVLA vs fp16 on a rented GPU.

**Bars.** E1: ≥ 3× control frequency vs vla.cpp on the Orin NX (lower than the paper's 6.19× because the NX has half the
AGX memory bandwidth; the paper's Orin variant is to be quoted if found). E2 (rig line): our SmolVLA in vla.cpp at
238 ms vs EagleVLA π0.5: which is faster per chunk, as a plain number.

## 5b. Bars alone (proposed 2026-11-12, research report)
**Bars.** E1: ≥ 3× control frequency vs vla.cpp on the Orin NX (lower than the paper's 6.19× because the NX has half the
AGX memory bandwidth; the paper's Orin variant is to be quoted if found). E2 (rig line): our SmolVLA in vla.cpp at
238 ms vs EagleVLA π0.5: which is faster per chunk, as a plain number.
Each bar is pass / fail / not proven; the claim is "not tested here" where the part text says so.

## 6. Checks before numbers
Two episodes through the full pipeline with shapes printed; one hand-computed example per metric (projects/offline-sprint/kit tests); build log kept; two failed attempts of the same fix = blocked. Shared facts (counts, revisions) printed by command from data/FACTS.json in the same turn.

## 7. Deviations
(empty; each later entry is numbered, dated and carries its reason)

## 7b. Open fields the prompt leaves to the protocol (owner fills or confirms at `go WS-242`; the worker invents no value)
none
Readback (protocol-readback agent, 2026-11-12) found further undefined points in this part; they are listed in journal/papers/offline-sprint-2026-11/BARS.md, section Readback ambiguities, and none is resolved by the worker.

## 8. Exploratory
Anything chosen after seeing data is labelled exploratory in RESULT. Nothing is exploratory at freeze.
