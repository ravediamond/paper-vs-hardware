# PROTOCOL: WS-250 Adaptive chunking via cross-attention dynamics (2609.00908), part H

Frozen before any number. Written in WS-242 on 2026-11-12. Status: confirmed (owner 2026-11-12, `go WS-242`, journal/workstack/GO.txt lines 24-25).
Source of every bar: journal/prompts/2026-11-12_offline_sprint.md, Part H. A bar not confirmed by the owner is not a bar.
Tested offline only: no arm, no teleop, no new recording. Cap $0. Timing window: -.

## 1. Question
Does action-expert cross-attention entropy track action error in SmolVLA beyond the horizon index?

## 2. Data
10 held-out bowls demos, `smolvla_iter0`; layer / head mapping to the paper's pi0.5 definition documented. Pinned revisions come from data/FACTS.json (keys above) and are copied here by the run step before scoring.
Standing caveat printed in RESULT: demo-based validation cannot see initiation failures (journal/papers/offline-sprint-2026-11/CANDIDATES.md), so open-loop error is never written as a success proxy.

## 3. Metric and statistics
Unit of resampling: partial Spearman (entropy vs L1 error | horizon index), CI over episodes. Statistics as the rig does it: episode-level bootstrap, 2,000 resamples, seed 0; AUROC with its CI; balanced accuracy; Wilson for proportions; identity / length null always reported (elapsed time is a strong failure baseline on this rig, WS-085) [prompt, Shared facts].
Paper values (equations with page numbers, reported numbers, prompt recipes) are extracted by the `reader` subagent from the library PDF, re-checked row by row, and written to projects/adaptive-chunking/PAPER_FACTS.md before scoring; this fills the method, it changes no bar.

## 4. Baselines
Identity / length null and elapsed time always reported, same-set comparisons only. Part baselines are in the part text in section 5.

## 5. Part text and bars (verbatim from the prompt)
## Part H: WS-250 · Adaptive chunking (2609.00908): does cross-attention entropy track action error in SmolVLA?

Slug `adaptive-chunking`. Hook SmolVLA's action-expert cross-attention (document the layer / head mapping to the paper's
π0.5 definition; it differs, say how). On the 10 held-out demos: per chunk position, entropy and L1 error to the
ground-truth action. Baseline: horizon index alone.

**Bar.** H1: partial Spearman (entropy vs error, controlling for horizon index) ≥ 0.3, CI over episodes above 0. The
success-rate claim needs the arm: printed as "not tested".

## 5b. Bars alone (owner 2026-11-12)
**Bar.** H1: partial Spearman (entropy vs error, controlling for horizon index) ≥ 0.3, CI over episodes above 0. The
success-rate claim needs the arm: printed as "not tested".
Each bar is pass / fail / not proven; the claim is "not tested here" where the part text says so.

## 6. Checks before numbers
Two episodes through the full pipeline with shapes printed; one hand-computed example per metric (projects/offline-sprint/kit tests); hook output shapes checked on 2 episodes. Shared facts (counts, revisions) printed by command from data/FACTS.json in the same turn.

## 7. Deviations
(empty; each later entry is numbered, dated and carries its reason)

## 7b. Open fields and global resolutions (owner `go WS-242` confirmed the recommended resolutions in journal/papers/offline-sprint-2026-11/BARS.md, section Recommended resolutions)
Global: CI = 95 % percentile bootstrap, 10,000 resamples, resampled by episode (this replaces the 2,000 above for the CI; seed 0). "Not proven" = the CI straddles the bar. Ties get average rank. H1 uses the point estimate for the 0.3 threshold and the CI lower bound for "above 0". "Unclear" follows the site rule (under 20 positive cases or an open confound).
Layer / head aggregation of the cross-attention (readback point H): the recommended resolutions give no value. The run step reads the paper's definition (PAPER_FACTS.md) and the SmolVLA action-expert layout, records the aggregation before any entropy is scored; if the paper gives none, the run stops `waiting-owner` with `needs-from-owner: aggregation for H`. The worker picks no value.
Readback (protocol-readback agent, 2026-11-12) found further undefined points in this part; they are listed in journal/papers/offline-sprint-2026-11/BARS.md, section Readback ambiguities, and none is resolved by the worker.

## 8. Exploratory
Anything chosen after seeing data is labelled exploratory in RESULT. Nothing is exploratory at freeze.

## 7c. Open items from the read-back (2026-11-14; recorded, not resolved, no threshold touched)
- Pass is both conditions of H1 together (point estimate ≥ 0.3 and CI lower bound above 0), as the bar reads. Fail and "not proven" beyond "the CI straddles the bar" are not defined for a CI that contains 0.3 only; the owner confirms at the result review.
- The 2,000 resamples of section 3 apply to any statistic other than the H1 CI; the H1 CI uses the 10,000 of 7b.
- Horizon index = position within the chunk; entropy target, L1 reduction over action dimensions, chunk stride and the partial-correlation form (rank residualisation) are read from the paper and the SmolVLA config into PAPER_FACTS.md before scoring; any that the paper does not fix stops the run at `waiting-owner`.
- With 10 episodes a 95 % CI is wide; "not proven" is a possible honest outcome.
