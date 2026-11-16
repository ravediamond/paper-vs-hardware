# PROTOCOL: WS-243 Does validation loss predict real-robot success (2611.00283), part A

Frozen before any number. Written in WS-242 on 2026-11-12. Status: confirmed by the owner go WS-242, 2026-11-12 (WS-242 result in journal/workstack/QUEUE.md; bars unchanged).
Source of every bar: journal/prompts/2026-11-12_offline_sprint.md, Part A. A bar not confirmed by the owner is not a bar.
Tested offline only: no arm, no teleop, no new recording. Cap $4. Timing window: -.

## 1. Question
Does the paper's hold-out action error reproduce its per-policy and across-policy rho to success on its released checkpoints?

## 2. Data
fysical/greenball_pool_225_v1 (Apache-2.0) + released per-checkpoint models; paper_success.csv copied from the paper's tables; transfer on FACTS `so101_bowls_all_trimmed` (held-out = 10 highest episode indices), `smolvla_iter0`. Pinned revisions come from data/FACTS.json (keys above) and are copied here by the run step before scoring.
Standing caveat printed in RESULT: demo-based validation cannot see initiation failures (journal/papers/offline-sprint-2026-11/CANDIDATES.md), so open-loop error is never written as a success proxy.

## 3. Metric and statistics
Unit of resampling: checkpoint (Spearman rho, bootstrap over checkpoints). Statistics as the rig does it: episode-level bootstrap, 2,000 resamples, seed 0; AUROC with its CI; balanced accuracy; Wilson for proportions; identity / length null always reported (elapsed time is a strong failure baseline on this rig, WS-085) [prompt, Shared facts].
Paper values (equations with page numbers, reported numbers, prompt recipes) are extracted by the `reader` subagent from the library PDF, re-checked row by row, and written to projects/val-loss-so101/PAPER_FACTS.md before scoring; this fills the method, it changes no bar.

## 4. Baselines
Identity / length null and elapsed time always reported, same-set comparisons only. Part baselines are in the part text in section 5.

## 5. Part text and bars (verbatim from the prompt)
## Part A: WS-243 · Validation loss vs real success on the SO-101 (2611.00283), reproduced without the robot

Slug `val-loss-so101`. Inputs: the released dataset and per-checkpoint models of the paper (CANDIDATES.md row 243); the
paper's per-checkpoint success rates **copied from its tables** into `projects/val-loss-so101/paper_success.csv` with
table and page (two-person rule: the `reader` subagent extracts, you re-check every row against the PDF).

1. Reimplement the paper's hold-out action error exactly as its method section defines it (horizon, normalisation,
   which held-out demos; their scorer is not public). Check on 2 checkpoints that your number matches any value the
   paper prints; if no value is printed, say so.
2. Score all released checkpoints (ACT, Diffusion Policy, SmolVLA on the Orin; π0.5 checkpoints on vast if they do not
   fit, cap $4). Write `results/heldout_error.csv`.
3. Correlate against `paper_success.csv`: per policy Spearman ρ with bootstrap CI over checkpoints, across policies,
   SmolVLA among started rollouts if the paper gives the split. Baseline: number of training episodes as predictor.
4. Transfer (descriptive, n too small for a bar): the same error for our `smolvla_iter0`, ACT, VLA-JEPA, TurboVLA on the
   bowls held-out split, next to their recorded arm success (`grep -n "9/10\|success" journal/EXPERIMENTS.md | head`). Say plainly that n is tiny.

**Bars.** A1: reproduced per-policy ρ within ±0.10 of each reported value (pass if all four, partly if 2 to 3, fail
otherwise). A2: the across-policy sign (+) reproduced. Print the initiation-failure caveat from CANDIDATES.md.

## 5b. Bars alone (proposed 2026-11-12, research report)
**Bars.** A1: reproduced per-policy ρ within ±0.10 of each reported value (pass if all four, partly if 2 to 3, fail
otherwise). A2: the across-policy sign (+) reproduced. Print the initiation-failure caveat from CANDIDATES.md.
Each bar is pass / fail / not proven; the claim is "not tested here" where the part text says so.

## 6. Checks before numbers
Two episodes through the full pipeline with shapes printed; one hand-computed example per metric (projects/offline-sprint/kit tests); the hold-out error matches any value the paper prints on 2 checkpoints (else say none is printed). Shared facts (counts, revisions) printed by command from data/FACTS.json in the same turn.

## 7. Deviations
1. 2026-11-13, owner 'stride 5 ok': SmolVLA and Diffusion Policy final checkpoints are scored on every fifth hold-out frame (STRIDE=5), not every frame. Reason: stride 1 cost about 4.5 h per 20 checkpoints on the Orin for ACT (runs/WS-243/rho_act.md). ACT was scored at stride 1. The paper scored its intermediate checkpoints at stride 5 and its final ACT/DP/SmolVLA checkpoints at stride 1 (2611.00283 Section 4.1).
2. 2026-11-13: Diffusion Policy untrimmed benches 2 of 4 trained seeds and the paper does not name them (2611.00283 Table 2); all 4 seeds (20 checkpoints) are scored and the rho is reported on the 20, so n differs from the paper's 10.
3. 2026-11-15: pi0.5 expert is scored on 6 of the 15 planned checkpoints (plain S012, S025, S050, S100, S200 seed 0 and EMA S012 seed 0), final step 6000 only, EMA from the pretrained_model_ema subfolder, bf16 via cfg.dtype, stride 5, on a vast RTX 3090. The vast spend reached 4.135 USD against the 4 USD cap (download charges), so the other cells were not run (runs/WS-243/vast_launch3.log).

## 7b. Open fields the prompt leaves to the protocol (owner fills or confirms at `go WS-242`; the worker invents no value)
none
Readback (protocol-readback agent, 2026-11-12) found further undefined points in this part; they are listed in journal/papers/offline-sprint-2026-11/BARS.md, section Readback ambiguities, and none is resolved by the worker.

## 8. Exploratory
Anything chosen after seeing data is labelled exploratory in RESULT. Nothing is exploratory at freeze.
