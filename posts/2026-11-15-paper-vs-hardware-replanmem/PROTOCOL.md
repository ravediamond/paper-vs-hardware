# PROTOCOL: WS-249 RePlanMem-VLA (2610.22556), part G

Frozen before any number. Written in WS-242 on 2026-11-12. Status: (proposed 2026-11-12, research report); becomes "(owner 2026-MM-DD)" on `go WS-242`.
Source of every bar: journal/prompts/2026-11-12_offline_sprint.md, Part G. A bar not confirmed by the owner is not a bar.
Tested offline only: no arm, no teleop, no new recording. Cap $0. Timing window: -.

## 1. Question
Does chunk-revision disagreement detect task events (gripper transitions, object-in-bowl) from SmolVLA replay?

## 2. Data
10 held-out bowls demos (FACTS `so101_bowls_all_trimmed`), `smolvla_iter0` replay with re-planning every k steps (k from the paper); events from dataset state only, matched within +-0.5 s. Pinned revisions come from data/FACTS.json (keys above) and are copied here by the run step before scoring.
Standing caveat printed in RESULT: demo-based validation cannot see initiation failures (journal/papers/offline-sprint-2026-11/CANDIDATES.md), so open-loop error is never written as a success proxy.

## 3. Metric and statistics
Unit of resampling: frame-level event ROC-AUC, bootstrap over episodes. Statistics as the rig does it: episode-level bootstrap, 2,000 resamples, seed 0; AUROC with its CI; balanced accuracy; Wilson for proportions; identity / length null always reported (elapsed time is a strong failure baseline on this rig, WS-085) [prompt, Shared facts].
Paper values (equations with page numbers, reported numbers, prompt recipes) are extracted by the `reader` subagent from the library PDF, re-checked row by row, and written to projects/replanmem/PAPER_FACTS.md before scoring; this fills the method, it changes no bar.

## 4. Baselines
Identity / length null and elapsed time always reported, same-set comparisons only. Part baselines are in the part text in section 5.

## 5. Part text and bars (verbatim from the prompt)
## Part G: WS-249 · RePlanMem-VLA (2610.22556): chunk-revision disagreement as a free event detector

Slug `replanmem`. Replay `smolvla_iter0` on the 10 held-out bowls demos with re-planning every k steps (k from the
paper); disagreement = their formula over the overlap. Ground-truth events from the dataset state only: gripper
close and open transitions, and the object-in-bowl frame where it can be derived from state (else gripper events only,
said so). Events matched within ±0.5 s. Baselines: frame-difference magnitude, uniform sampling.

**Bar.** G1: ROC-AUC ≥ 0.85 for events. Say in RESULT that the memory benefit itself is closed-loop and not tested.

## 5b. Bars alone (proposed 2026-11-12, research report)
**Bar.** G1: ROC-AUC ≥ 0.85 for events. Say in RESULT that the memory benefit itself is closed-loop and not tested.
Each bar is pass / fail / not proven; the claim is "not tested here" where the part text says so.

## 6. Checks before numbers
Two episodes through the full pipeline with shapes printed; one hand-computed example per metric (projects/offline-sprint/kit tests); event list derived from state is printed per episode before scoring. Shared facts (counts, revisions) printed by command from data/FACTS.json in the same turn.

## 7. Deviations
1. 2026-11-13: fields the part text leaves open, filled by the worker as exploratory, no bar changed. (a) "k from the paper" read as the paper's execution stride H; H=1 (primary) and H=4, chunk length K=8 (paper) primary and K=50 (native SmolVLA) secondary; one stride-1 replay is stored and H=4 is a subset of it. (b) Gripper events: crossing of the episode midpoint (max+min)/2 of gripper state, down = close, up = open; positive frame = within +-15 frames (0.5 s) of an event. (c) Object-in-bowl not derivable from state: gripper events only. (d) Pooled frame-level AUC, average ranks, 95 % percentile bootstrap over episodes; per-episode and per-type AUC exploratory. (e) Verdict: point estimate and CI are both printed; "not proven" is undefined in the protocol, so no verdict beyond "meets / below bar" is written. (f) Disagreement uses the raw previous chunk, not an executed-chunk history (replay is open loop on demos). Reason: values not given in the prompt or protocol; scripts projects/replanmem/replay.py and score.py.
2. 2026-11-13: smolvla_iter0 was trained on all 182 bowls episodes including the 10 held-out (journal/workstack/notes/WS-167.md): the replay is in-sample, printed in RESULT.

## 7b. Open fields the prompt leaves to the protocol (owner fills or confirms at `go WS-242`; the worker invents no value)
none
Readback (protocol-readback agent, 2026-11-12) found further undefined points in this part; they are listed in journal/papers/offline-sprint-2026-11/BARS.md, section Readback ambiguities, and none is resolved by the worker.

## 8. Exploratory
Anything chosen after seeing data is labelled exploratory in RESULT. Nothing is exploratory at freeze.
