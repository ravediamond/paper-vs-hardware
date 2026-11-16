# PROTOCOL: WS-251 Foresight-lite (2606.23085), part I

Frozen before any number. Written in WS-242 on 2026-11-12. Status: (proposed 2026-11-12, research report); becomes "(owner 2026-MM-DD)" on `go WS-242`.
Source of every bar: journal/prompts/2026-11-12_offline_sprint.md, Part I. A bar not confirmed by the owner is not a bar.
Tested offline only: no arm, no teleop, no new recording. Cap $4. Timing window: maxn (timing).

## 1. Question
Does the small LeWM detector match a frozen V-JEPA 2 detector for failure detection, at lower latency?

## 2. Data
FACTS `rollouts` (69) + ArmnetBench, folds fixed and committed before training, leave-one-policy-out where possible; features: V-JEPA 2 encoder (no AC predictor), LeWM `w1_checkpoint` latents and predicted latent, DINOv3 frames. Pinned revisions come from data/FACTS.json (keys above) and are copied here by the run step before scoring.

Pinned revisions (printed from data/FACTS.json by the run step, 2026-11-13): rollouts `ravediamond/so101-bowls-policy-rollouts` @ bad1c8ea363789f5f55f9098e775f7361a0f019f (69 episodes, 44 success / 25 failure); armnetbench `armnet/armnetbench_v01_lerobot_so101` @ 1db69c82b589c7172ee31a6b8f7ef58d1fc2c663 (2,499 episodes, 2,099 rollouts, 400 teleop); w1_checkpoint `ravediamond/lewm-w2-so101-bowls` file w1/weights_final.pt @ d0336db6e13d7477d72c33261e0892969fc035c0.
Standing caveat printed in RESULT: demo-based validation cannot see initiation failures (journal/papers/offline-sprint-2026-11/CANDIDATES.md), so open-loop error is never written as a success proxy.

## 3. Metric and statistics
Unit of resampling: episode (AUROC, bootstrap over episodes); per-step latency. Statistics as the rig does it: episode-level bootstrap, 2,000 resamples, seed 0; AUROC with its CI; balanced accuracy; Wilson for proportions; identity / length null always reported (elapsed time is a strong failure baseline on this rig, WS-085) [prompt, Shared facts].
Paper values (equations with page numbers, reported numbers, prompt recipes) are extracted by the `reader` subagent from the library PDF, re-checked row by row, and written to projects/foresight/PAPER_FACTS.md before scoring; this fills the method, it changes no bar.

## 4. Baselines
Identity / length null and elapsed time always reported, same-set comparisons only. Part baselines are in the part text in section 5.

## 5. Part text and bars (verbatim from the prompt)
## Part I: WS-251 · Foresight-lite (2606.23085): does a small JEPA world model do the job of V-JEPA 2-AC for failure detection?

Slug `foresight`. Labelled rollouts: own 69 + ArmnetBench (fixed folds, leave-one-policy-out where possible, folds
committed before training). Features: (a) frozen V-JEPA 2 encoder (no AC predictor, which is not released; say so), on
vast if the Orin is too slow (cap $4); (b) LeWM `w1_checkpoint` per-camera latents and its predicted next latent;
(c) DINOv3 frame features. Same small causal head (MLP or LSTM, chosen in the protocol) on each, trained on outcome labels
only; functional conformal thresholds as the paper.

**Bars.** I1: the LeWM detector's AUROC is within 0.05 of the V-JEPA 2 one. I2: its per-step latency on the Orin is ≥ 5×
lower (`window: maxn` for the timing). I3 (rig line): any of them vs elapsed time.

## 5b. Bars alone (proposed 2026-11-12, research report)
**Bars.** I1: the LeWM detector's AUROC is within 0.05 of the V-JEPA 2 one. I2: its per-step latency on the Orin is ≥ 5×
lower (`window: maxn` for the timing). I3 (rig line): any of them vs elapsed time.
Each bar is pass / fail / not proven; the claim is "not tested here" where the part text says so.

## 6. Checks before numbers
Two episodes through the full pipeline with shapes printed; one hand-computed example per metric (projects/offline-sprint/kit tests); head architecture (MLP or LSTM) fixed in section 3 below before training; folds committed. Shared facts (counts, revisions) printed by command from data/FACTS.json in the same turn.

## 7. Deviations
1. 2026-11-13. The owner's `go WS-242` confirmed the recommended resolutions in journal/papers/offline-sprint-2026-11/BARS.md (commit 28af116c, "Recommended resolutions"): MLP head, two layers; I1 one-sided with the LeWM latent feature; I2 head-only latency; CI = 95 % percentile bootstrap with 10,000 resamples, paired by episode; "not proven" = CI straddles the bar; AUROC ties average rank. The 10,000 resamples replace the 2,000 in section 3. Reason: owner go on BARS.md; no value chosen by the worker.
2. 2026-11-13. The V-JEPA 2-AC predictor is not released, so feature (a) is the encoder latent only (the prompt says so; PAPER_FACTS.md Table 13 row).

3. 2026-11-14. Scope: the scored run covers the own 69 rollouts only; ArmnetBench (fixed in §2) is not run yet, because its video (60.5 GB at 1db69c82) exceeds free disk (23 GB, floor 10 GB). The owner chooses vast, front camera only, or skip; until then every bar is reported for the 69 rollouts and ArmnetBench as "not tested here". Found by the run-auditor (AUDIT.md F1). No bar changed.
4. 2026-11-14. Engineering, by owner instruction (QUEUE log 2026-11-14 07:53): ArmnetBench features are extracted by streaming instead of a full download. projects/foresight/armnet_stream.py fetches the video files an episode needs (hf_hub_download per file, at most 210 MB each), writes one npz per episode and model, and deletes each file after its last episode; downloads pause while free disk would fall under 10 GB. Same data (1db69c82), same folds (folds.json), same feature code as extract_features.py and the W1 encoder. Two choices this needs and the 69-rollout run did not: the cameras are ArmnetBench `front` (in the role of `front_top_camera`) and `wrist`; end = T, since ArmnetBench has no reset segment. Check: 3 episodes, three models, no NaN (journal/workstack/runs/WS-251/armnet_check.log). No bar changed.

## 7b. Open fields the prompt leaves to the protocol (owner fills or confirms at `go WS-242`; the worker invents no value)
head architecture, MLP or LSTM (prompt: chosen in the protocol; no value given)
Readback (protocol-readback agent, 2026-11-12) found further undefined points in this part; they are listed in journal/papers/offline-sprint-2026-11/BARS.md, section Readback ambiguities, and none is resolved by the worker.

## 8. Exploratory
Anything chosen after seeing data is labelled exploratory in RESULT. Nothing is exploratory at freeze.
