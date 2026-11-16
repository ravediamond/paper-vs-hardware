# WS-246 result: VLA-FAIL (2606.21386) ACC + LLMD failure monitor on SmolVLA, SO-101 bowls rollouts

Protocol `projects/vla-fail/PROTOCOL.md` (frozen 13784f6, method §3b from the paper with page numbers, deviations in §7
and below). Numbers come from `projects/vla-fail/results/score.json` (summary), `projects/vla-fail/results/score.csv`
(one row per evaluation episode), and `runs/WS-246/timing/roll/meta.json` (overhead). Ledger entry:
`journal/workstack/runs/WS-246/score.txt`.

**Tested offline only.** These scores come from a replay of `smolvla_iter0` on logged observations. They are not the
deployed chunks, and the arm was never moved.

**Verdict.** The fused ACC + LLMD monitor does not reach D1. Its AUROC on the 47 evaluation episodes is 0.5627 (CI
0.3823 to 0.7291), and at the conformal threshold it raises an alarm on 4 of the 22 held-out successes (FPR 0.1818).
It does beat the rig's stall rule (D2), but only because that rule scores below chance on this set. It does not beat
elapsed time (D3). Most of the signal is in LLMD alone (AUROC 0.8127, CI 0.6667 to 0.9304). ACC alone scores 0.3655,
below chance. Under the paper's OR fusion, ACC dilutes LLMD.

## Data

- Rollouts: FACTS `rollouts` @ bad1c8ea363789f5f55f9098e775f7361a0f019f, 69 episodes (44 S / 25 F), labels from
  `meta/rollout_labels.csv`. Calibration = 22 successes drawn with seed 0 (list in score.json `calibration_episodes`).
  Evaluation = the other 22 successes + all 25 failures (n = 47).
- Policy: `smolvla_iter0` @ c1d76f627a559f488d9b043d20036171b3cca604, chunk H = 50, replanned every k = R = 10 frames.
- LLMD fit: every 10th frame of `so101_bowls_all_trimmed` @ 4e5c6fda8dc5ce2252214bc086181d3df8b594b0, episodes 0..171 (5908 frames, `runs/WS-246/fit/fit_meta.json`), fit
  in `runs/WS-246/fit/fit.npz`.
- Second corpus: none. LICENCES.md lists no ArmnetBench policy weights for this part, so these are our own rollouts only.

## Bars (protocol §5, owner resolutions §7b)

| bar | measured (score.json key) | result |
|---|---|---|
| D1 ACC+LLMD AUROC ≥ 0.75 and ≤ 10 % FPR on successes | AUROC 0.5627 (CI 0.3823 to 0.7291), `auroc.fused`. FPR 0.1818 = 4 / 22 (Wilson 0.0731 to 0.3852), `threshold` | **fail** on both clauses |
| D2 beats the heuristic by ≥ 0.05 AUROC, paired CI above 0 | fused − stall 0.3891 (CI 0.1391 to 0.6148), `d2_fused_minus_stall`. Stall AUROC 0.1736 | **pass**, see the caveat below |
| D3 vs elapsed time (reported whatever D1 says) | fused − elapsed −0.0555 (CI −0.2894 to 0.1701), `d3_fused_minus_elapsed`. Elapsed AUROC 0.6182 | fused does not beat elapsed time |

D2 caveat: the heuristic is the joint-velocity stall rule of `scripts/s29_score.py` with `stall_deg_s` = 0.0, as on file
in `shared/gate/data/2026-10-26_s29_robot_day/stall_calibration.json`. Its AUROC of 0.1736 puts it below chance on this
set. The pass therefore says that the fused score beats a rule that points the wrong way. It does not show that the
fused score is a good monitor.

## Other numbers (score.json)

| detector | AUROC (CI) | AUCPR (paper's metric, exploratory) |
|---|---|---|
| fused (OR of ranks) | 0.5627 (0.3823 to 0.7291) | 0.5545 |
| ACC | 0.3655 (0.2091 to 0.5301) | 0.4519 |
| LLMD | 0.8127 (0.6667 to 0.9304) | 0.7844 |
| stall | 0.1736 (0.0518 to 0.3169) | 0.4160 |
| elapsed | 0.6182 (0.4313 to 0.7953) | 0.5961 |

- Threshold run (conformal 5 % on calibration successes): 5 of 25 failures caught (Wilson 0.0886 to 0.3913), 20 missed.
  Median detection time 7.5 s before the episode ends (`threshold.detect_s_median`).
- LeWM surprise baseline, as the rig computed it: AUROC 0.7064 on all 69 episodes with 5-fold CV
  (`shared/gate/data/2026-10-22_reap/monitors.json`, `secondary_69.surprise.auroc`, EXPERIMENTS row 112). That set
  differs from this one, so it is not a paired comparison.
- Exploratory, chosen after data: on the SmolVLA-family episodes only (n = 17, 6 failures, `exploratory_smolvla_family`)
  the fused AUROC is 0.6818 and LLMD is 0.9394. With fewer than 20 failures, this subset is unclear by the site rule.

## Overhead on the Orin (MAXN_SUPER, 2026-11-14 01:40 to 01:47, `runs/WS-246/timing/WINDOW.txt`)

From `runs/WS-246/timing/roll/meta.json`: 3 episodes, 223 replans, medians per replan.

| part | ms |
|---|---|
| LLMD feature (extra pass to the first denoise step from the fixed noise) | 481.69 |
| Mahalanobis over H = 50 tokens | 47.54 |
| chunk generation (the policy's own cost, shown for scale) | 1070.67 |

ACC needs no network pass, only arithmetic on two chunks on the CPU, and it was not timed on its own. Its real cost is
having to replan every k steps. The deployed policy runs open-loop over 50 steps.

## Deviations (protocol §7)

1. ACC over the six joint and gripper action dims instead of end-effector xyz (frozen before data).
2. The rollouts logged no chunks, no sampling seed and no overlap, and `smolvla_iter0` ran with n_action_steps = 50 = the
   chunk size, so ACC is undefined on the deployed chunks. ACC and LLMD come from a replay replanned every 10 frames
   (`runs/WS-246/check.log`). Prompt step 1 asks for exactly this deviation.
3. The monitor is `smolvla_iter0` replayed on every episode, including the five non-SmolVLA policies. Failure labels
   therefore mix the monitor's quality with differences between policies. The per-policy mean scores are in
   `per_policy_mean_scores_exploratory`.
4. `projects/vla-fail/PAPER_FACTS.md` was not written. The equations and constants used are in protocol §3b, with
   their page numbers. No paper number is compared here: the paper reports AUCPR / AUCPDT on its own tasks.
5. The run-auditor (WS-231) is not installed as an agent (owner step pending), so this item has no AUDIT.md.

## What would need the arm

ACC on the chunks the policy actually deploys needs live rollouts with overlapping chunks (n_action_steps < 50). An
online alarm would also need the LLMD feature pass (481.69 ms median) to fit inside the control loop.
