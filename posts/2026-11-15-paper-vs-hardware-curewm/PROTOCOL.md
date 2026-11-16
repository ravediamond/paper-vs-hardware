# PROTOCOL: WS-252 CureWM diagnostic (2610.09134), part J

Frozen before any number. Written in WS-242 on 2026-11-12. Status: bars confirmed by the owner at `go WS-242` (2026-11-12, GO.txt lines 24-25); `go WS-252` at GO.txt line 28.
Source of every bar: journal/prompts/2026-11-12_offline_sprint.md, Part J. A bar not confirmed by the owner is not a bar.
Tested offline only: no arm, no teleop, no new recording. Cap $0. Timing window: -.

## 1. Question
Do LeWM rollouts under failing actions land closer to the recorded success future than the failure future (optimism)?

## 2. Data
FACTS `rollouts` (25 failures, 44 successes), `w1_checkpoint`; matching threshold in latent distance fixed in the protocol. Pinned revisions come from data/FACTS.json (keys above) and are copied here by the run step before scoring.
Standing caveat printed in RESULT: demo-based validation cannot see initiation failures (journal/papers/offline-sprint-2026-11/CANDIDATES.md), so open-loop error is never written as a success proxy.

## 3. Metric and statistics
Unit of resampling: failure rollout (optimism rate, Wilson CI); baseline copy-last-frame. Statistics as the rig does it: episode-level bootstrap, 2,000 resamples, seed 0; AUROC with its CI; balanced accuracy; Wilson for proportions; identity / length null always reported (elapsed time is a strong failure baseline on this rig, WS-085) [prompt, Shared facts].
Paper values (equations with page numbers, reported numbers, prompt recipes) are extracted by the `reader` subagent from the library PDF, re-checked row by row, and written to projects/curewm/PAPER_FACTS.md before scoring; this fills the method, it changes no bar.

## 4. Baselines
Identity / length null and elapsed time always reported, same-set comparisons only. Part baselines are in the part text in section 5.

## 5. Part text and bars (verbatim from the prompt)
## Part J: WS-252 · CureWM diagnostic (2610.09134): is our LeWM optimistic about failures?

Slug `curewm`. For each failed own rollout, find a successful rollout with the closest initial frame (distance in LeWM
latent space, threshold in the protocol). Roll LeWM forward under the recorded failing actions; distance of the
predicted latents to the recorded success future vs the recorded failure future (the paper's latent-distance diagnostic,
quoted). Baseline: copy-last-frame predictor.

**Bar.** J1: report the optimism rate with CI; the claim is "confirmed on LeWM" if ≥ 50 % of failure predictions are
closer to the success future. The repair claim needs execution-verified counterfactuals (arm): "not tested".

## 5b. Bars alone (proposed 2026-11-12, research report)
**Bar.** J1: report the optimism rate with CI; the claim is "confirmed on LeWM" if ≥ 50 % of failure predictions are
closer to the success future. The repair claim needs execution-verified counterfactuals (arm): "not tested".
Each bar is pass / fail / not proven; the claim is "not tested here" where the part text says so.

## 6. Checks before numbers
Two episodes through the full pipeline with shapes printed; one hand-computed example per metric (projects/offline-sprint/kit tests); matching threshold written below before any rollout is scored. Shared facts (counts, revisions) printed by command from data/FACTS.json in the same turn.

## 7. Deviations
(empty; each later entry is numbered, dated and carries its reason)

## 7b. Open fields the prompt leaves to the protocol (owner fills or confirms at `go WS-242`; the worker invents no value)
latent-distance threshold for matching a failed rollout to a success with the closest initial frame (prompt: threshold in the protocol; no value given)
Readback (protocol-readback agent, 2026-11-12) found further undefined points in this part; they are listed in journal/papers/offline-sprint-2026-11/BARS.md, section Readback ambiguities, and none is resolved by the worker.

## 8. Exploratory
Anything chosen after seeing data is labelled exploratory in RESULT. Nothing is exploratory at freeze.

## 9. Open field resolved (owner 2026-11-12, `go WS-242`; source: journal/papers/offline-sprint-2026-11/BARS.md line 49)
Matching threshold J: median nearest-neighbour distance of success pairs (LeWM latent distance between initial frames, computed over the 44 successes). A failed rollout whose closest success lies above it is reported as unmatched and excluded from the optimism rate (count stated). Other readback ambiguities (BARS.md section Readback ambiguities) are not resolved by the worker; the run step records each as an open item.
