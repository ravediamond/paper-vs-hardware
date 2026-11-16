# PROTOCOL: WS-246 VLA-FAIL (2606.21386), part D

Frozen before any number. Written in WS-242 on 2026-11-12. Status: confirmed by the owner go WS-242, 2026-11-12 (WS-242 result in journal/workstack/QUEUE.md; bars unchanged). Method section 3b added in WS-246 on 2026-11-13 from the paper, before any number.
Source of every bar: journal/prompts/2026-11-12_offline_sprint.md, Part D. A bar not confirmed by the owner is not a bar.
Tested offline only: no arm, no teleop, no new recording. Cap $0. Timing window: maxn (overhead timing).

## 1. Question
Do action-chunk consistency (ACC) and last-layer Mahalanobis distance (LLMD) detect failures without failure data on this rig?

## 2. Data
FACTS `rollouts`; LLMD reference set = `so101_bowls_all_trimmed` train split; second corpus ArmnetBench rollouts of policies whose weights are available, else own rollouts only (said so). Pinned revisions come from data/FACTS.json (keys above) and are copied here by the run step before scoring.
Standing caveat printed in RESULT: demo-based validation cannot see initiation failures (journal/papers/offline-sprint-2026-11/CANDIDATES.md), so open-loop error is never written as a success proxy.

## 3. Metric and statistics
Unit of resampling: episode (AUROC, paired bootstrap over episodes); detection time before episode end. Statistics as the rig does it: episode-level bootstrap, 2,000 resamples, seed 0; AUROC with its CI; balanced accuracy; Wilson for proportions; identity / length null always reported (elapsed time is a strong failure baseline on this rig, WS-085) [prompt, Shared facts].
Paper values (equations with page numbers, reported numbers, prompt recipes) are extracted by the `reader` subagent from the library PDF, re-checked row by row, and written to projects/vla-fail/PAPER_FACTS.md before scoring; this fills the method, it changes no bar.

## 3b. Method from the paper (library PDF ~/workspace/papers/Safety/2606.21386v2-vla-fail.pdf; text in ~/scratch/WS-246/vla-fail.txt; page numbers are PDF pages)
- ACC, eq. (5), p5: ŝ_ACC^t = (1/(D(H−R))) Σ_{d=1..D} Σ_{i=1..H−R} |a^{t−1}_{R+i,d} − a^t_{i,d}| / v_d^t, comparing the unexecuted suffix of the previous chunk with the prefix of the new chunk, one sample per inference step (p4). The paper uses D = 3 (end-effector xyz, p5); SmolVLA on the SO-101 outputs joint targets, so D = the arm's joint dimensions of the action (deviation 1 below).
- Velocity normaliser, eq. (4), p5: v_d^t = max(max_s a^t_{s,d} − min_s a^t_{s,d}, v_min), s = 1..H−R, v_min = 0.01 (p5, p27); with joint actions in degrees v_min is kept at 0.01 in action units (deviation 1).
- Smoothing, eq. (6), p5: s_t^ACC = α s_{t−1}^ACC + (1−α) ŝ_t^ACC, α = 0.9 (p27).
- LLMD, eq. (3), p4: s_t^LLMD = max_{s=1..H} (f*(o_t)_s − µ_s)ᵀ (Σ_s + λI)⁻¹ (f*(o_t)_s − µ_s), f* = last-layer token feature before the action head, at flow time t = 0 with one fixed prior noise a0* ~ N(0, I) (eq. 1, p4; p27), λ = 1e-6 (p4, p27); per-token µ_s, Σ_s fit on the fine-tuning set (eq. 2, p4) = `so101_bowls_all_trimmed` minus the held-out split (the 10 highest episode indices, prompt Shared facts). No temporal smoothing (p4).
- Fusion, eq. (7), p5: alarm(t) = (s_t^ACC ≥ τ_ACC) ∨ (s_t^LLMD ≥ τ_LLMD). Threshold-free score (p7, §4.1): rank-transform each detector's scores to a uniform scale and fuse in the direction that equals the logical OR (the paper writes "take their minimum" with its rank orientation; here: episode score = max of the two ranks with high = anomalous, which is the same OR).
- Episode level: the first alarm, eq. (8), p7; so an episode crosses τ iff max_t s_t ≥ τ, and the episode score for AUROC = max over its steps of each detector, then fused as above. Detection time before episode end = (T − t_first alarm) / fps, failures with no alarm reported as missed.
- Re-planning interval k = R = 10 steps (paper Table 15, p28, "most real tasks"); H = smolvla_iter0's chunk size, read from its config at the run step. One sample per step for ACC, one fixed noise for LLMD (p27).
- Calibration: constant conformal band at significance 0.05 on successes (p21, p27-28); here on a random half of the 44 successes (seed 0), evaluated on the rest plus all failures (section 7b).
- The paper reports AUCPR and AUCPDT, not AUROC (Table 1 p6, Table 2 p8); AUROC is this protocol's metric (prompt), AUCPR is reported next to it as the paper's metric, exploratory.

## 4. Baselines
Identity / length null and elapsed time always reported, same-set comparisons only. Part baselines are in the part text in section 5.

## 5. Part text and bars (verbatim from the prompt)
## Part D: WS-246 · VLA-FAIL (2606.21386): failure detection from action-chunk consistency and last-layer distance

Slug `vla-fail`. No code: implement ACC and LLMD from the paper (equations quoted with page numbers in the protocol).

1. Check first what `rollouts` logged: observations, state, the executed chunk, sampling seed, chunk overlap. If chunks
   cannot be regenerated identically (no seed), replay `smolvla_iter0` on the logged observations with a fixed seed and
   say it is a replay, not the deployed chunks. If execution was fully open-loop per chunk (no overlap), ACC is
   undefined: compute it on a re-planned replay every k steps (k from the paper) and label it a deviation.
2. LLMD: Mahalanobis distance of the last-layer feature to the fine-tuning set (`so101_bowls_all_trimmed` train split).
3. Thresholds calibrated on successes only (conformal, 5 % FPR), episode-level AUROC and detection time before episode
   end. Baselines: gripper-stall / action-magnitude heuristic, elapsed time, LeWM surprise (`w1_checkpoint`, as the rig
   computed it before; cite the row). Second corpus: ArmnetBench rollouts of policies whose weights are available, else
   our rollouts only (say so).
4. Overhead: ms per step of ACC and LLMD on the Orin (`window: maxn`).

**Bars.** D1: ACC+LLMD AUROC ≥ 0.75 and at ≤ 10 % FPR on successes. D2: beats the heuristic by ≥ 0.05 AUROC (paired CI
above 0). D3 (rig line): vs elapsed time, reported whatever D1 says.

## 5b. Bars alone (proposed 2026-11-12, research report)
**Bars.** D1: ACC+LLMD AUROC ≥ 0.75 and at ≤ 10 % FPR on successes. D2: beats the heuristic by ≥ 0.05 AUROC (paired CI
above 0). D3 (rig line): vs elapsed time, reported whatever D1 says.
Each bar is pass / fail / not proven; the claim is "not tested here" where the part text says so.

## 6. Checks before numbers
Two episodes through the full pipeline with shapes printed; one hand-computed example per metric (projects/offline-sprint/kit tests); what `rollouts` logged (observations, state, chunk, seed, overlap) is printed first; replay and k-step re-planning are labelled deviations. Shared facts (counts, revisions) printed by command from data/FACTS.json in the same turn.

## 7. Deviations
1. (2026-11-13, before any number) ACC on SmolVLA joint-target actions over the arm's action dimensions instead of end-effector xyz (paper p5): the SO-101 policy has no end-effector action output. v_min kept at the paper's 0.01 in action units.
2. (2026-11-13, before any number) No chunks, seed or overlap logged; smolvla_iter0 n_action_steps 50 = chunk size: ACC and LLMD from a replay re-planned every k = 10 frames (prompt step 1; runs/WS-246/check.log).
3. (2026-11-13, before any number) Monitor = smolvla_iter0 replayed on all 69 episodes, including non-SmolVLA policies; SmolVLA-family subset exploratory.
4. (2026-11-14) PAPER_FACTS.md not written; equations and constants are those of section 3b. No paper number is compared.

## 7b. Open fields and readback points
Resolved by the owner go WS-242 (journal/papers/offline-sprint-2026-11/BARS.md, "Recommended resolutions"; journal/workstack/GO.txt). Global: CI = 95 % percentile bootstrap, 10,000 resamples, paired by episode where the comparison is paired; "not proven" = the CI straddles the bar; a bar quoting a point estimate uses the point estimate; "unclear" follows the site rule (under 20 positive cases or an open confound).
Part D: calibration on a random half of successes (seed 0); k = the paper's k (R = 10, section 3b); bar D1 kept at ≤ 10 % FPR with calibration at 5 %. ACC + LLMD combination: the paper's OR rule (section 3b, from the paper, not chosen here). LeWM surprise baseline: W1 L2 surprise as computed in EXPERIMENTS row 112 (REAP monitors) and scripts/s29_score.py `w1_surprise`.
**Open, owner to decide before the run step (the worker invents no value):** the "gripper-stall / action-magnitude heuristic" of D2 is defined neither in the prompt, the resolutions nor the paper (the paper has no such baseline, p5-6). Candidate on file: the rig's joint-velocity stall rule of scripts/s29_score.py (`stall`, fixed by the owner 2026-10-26, calibration in stall_calibration.json). D2 is not scored until the owner names the heuristic.

Wording fixes after readback (2026-11-13, no value chosen):
- Labels: meta/rollout_labels.csv of FACTS `rollouts` at its pinned revision (44 S / 25 F). Evaluation set = all 25 failures + the 22 successes not used for calibration; the FPR of D1 is measured on those 22 successes. The bowls held-out split (10 highest indices) only removes episodes from the LLMD fit set.
- Rank transform for fusion: ranks over the evaluation set, ties get the average rank (owner global rule).
- Elapsed time = episode length in seconds as the episode score, as WS-085 computed it (EXPERIMENTS row 139).
- Second corpus: ArmnetBench policies whose weights LICENCES.md lists as available; none → own rollouts only, said so.
**Also open for the owner (same stop):** (a) bootstrap size: §3 copies the prompt's 2,000 resamples (seed 0), the go WS-242 resolution says 10,000; (b) D1 when the AUROC point is ≥ 0.75 but its CI lower bound is below: the resolution says both "point estimate governs" and "not proven = CI straddles".

## 8. Exploratory
Anything chosen after seeing data is labelled exploratory in RESULT. Nothing is exploratory at freeze.
