# PROTOCOL: WS-248 TOPReward (extension of WS-085) (2602.19313), part F

Frozen before any number. Written in WS-242 on 2026-11-12. Status: (proposed 2026-11-12, research report); becomes "(owner 2026-MM-DD)" on `go WS-242`.
Source of every bar: journal/prompts/2026-11-12_offline_sprint.md, Part F. A bar not confirmed by the owner is not a bar.
Tested offline only: no arm, no teleop, no new recording. Cap $2 (only if 8B per-prefix scores are missing). Timing window: -.

## 1. Question
Is TOPReward's progress (VOC) high on successes, and does an Orin-sized model keep the AUROC?

## 2. Data
WS-085 scores (journal/papers/failure-monitors/topreward/), FACTS `rollouts` (44 own successes, 69 rollouts), ArmnetBench set of WS-085; prompt fixed as WS-085. Pinned revisions come from data/FACTS.json (keys above) and are copied here by the run step before scoring.
Standing caveat printed in RESULT: demo-based validation cannot see initiation failures (journal/papers/offline-sprint-2026-11/CANDIDATES.md), so open-loop error is never written as a success proxy.

## 3. Metric and statistics
Unit of resampling: episode (VOC, AUROC, bootstrap over episodes); time per episode logged. Statistics as the rig does it: episode-level bootstrap, 2,000 resamples, seed 0; AUROC with its CI; balanced accuracy; Wilson for proportions; identity / length null always reported (elapsed time is a strong failure baseline on this rig, WS-085) [prompt, Shared facts].
Paper values (equations with page numbers, reported numbers, prompt recipes) are extracted by the `reader` subagent from the library PDF, re-checked row by row, and written to projects/topreward-v2/PAPER_FACTS.md before scoring; this fills the method, it changes no bar.

## 4. Baselines
Identity / length null and elapsed time always reported, same-set comparisons only. Part baselines are in the part text in section 5.

## 5. Part text and bars (verbatim from the prompt)
## Part F: WS-248 · TOPReward, extension of WS-085: progress (VOC) and an Orin-sized model

Slug `topreward-v2`. Read WS-085's protocol and RESULT first (`journal/papers/failure-monitors/topreward/`); reuse its
scores for Qwen3-VL-8B, do not rescore them.

1. VOC on successful episodes with the 8B scores already computed (if per-prefix scores were not saved, recompute on the
   44 own successes only, on the Orin if it fits, else stop at `go vast WS-248`, cap $2).
2. Qwen3-VL-4B (and 2B if 4B does not fit) in 4-bit on the Orin through the LeRobot `topreward` reward model, 16 frames,
   prompt fixed as WS-085: VOC on successes, AUROC success vs failure on the 69 own rollouts and on the WS-085
   ArmnetBench set if time allows (log the time per episode).
3. Baselines: linear time ramp (VOC), elapsed time (AUROC).

**Bars.** F1: VOC ≥ 0.80 on successful bowls episodes (8B). F2: the Orin model keeps AUROC within 0.05 of the 8B on the
same episodes. F3 (rig line, already known): TOPReward vs elapsed time, the WS-085 number cited, plus the 4B one.

## 5b. Bars alone (proposed 2026-11-12, research report)
**Bars.** F1: VOC ≥ 0.80 on successful bowls episodes (8B). F2: the Orin model keeps AUROC within 0.05 of the 8B on the
same episodes. F3 (rig line, already known): TOPReward vs elapsed time, the WS-085 number cited, plus the 4B one.
Each bar is pass / fail / not proven; the claim is "not tested here" where the part text says so.

## 6. Checks before numbers
Two episodes through the full pipeline with shapes printed; one hand-computed example per metric (projects/offline-sprint/kit tests); WS-085 protocol and RESULT read first; 8B scores reused, not rescored. Shared facts (counts, revisions) printed by command from data/FACTS.json in the same turn.

## 7. Deviations
1. 2026-11-15: F2 ran Qwen3-VL-4B-Instruct in bf16 (8.3 GB), not 4-bit: bitsandbytes has no working aarch64 CUDA path in the lerobot image and a pip install stalled; the bf16 model fits the Orin (11 GB container cap). Bars unchanged. The ArmnetBench half of F2 (2,047 episodes, about 16 s each, about 9 h) was not run.

## 7b. Open fields the prompt leaves to the protocol (owner fills or confirms at `go WS-242`; the worker invents no value)
none
Readback (protocol-readback agent, 2026-11-12) found further undefined points in this part; they are listed in journal/papers/offline-sprint-2026-11/BARS.md, section Readback ambiguities, and none is resolved by the worker.

## 8. Exploratory
Anything chosen after seeing data is labelled exploratory in RESULT. Nothing is exploratory at freeze.
