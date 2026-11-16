# WS-243 result: hold-out action error vs success, released SO-101 checkpoints (2611.00283)

Per-line Spearman rho of hold-out action error (MAE) against the pooled-budget success rate (paper_success.csv). Source: runs/WS-243/rho_all.md, from runs/WS-243/err_{act,smolvla,dp_trim,dp_untrim,pi05}.csv.

| line | n ckpts | rho (ours) | 95% CI | paper rho | diff | within 0.10 |
|---|---|---|---|---|---|---|
| ACT | 20 | -0.91 | -0.97 to -0.70 | -0.88 | -0.03 | yes |
| SmolVLA | 20 | -0.69 | -0.92 to -0.21 | -0.68 | -0.01 | yes |
| DP trimmed | 10 | -0.49 | -0.93 to +0.25 | -0.48 | -0.01 | yes |
| DP untrimmed | 20 | -0.44 | -0.79 to +0.12 | -0.23 | -0.21 | no |
| pi0.5 expert | 6 | -0.87 | -1.00 to -0.20 | -0.55 | -0.32 | no |

- **A1: partly.** 3 of the 5 Table 3 lines are within 0.10 (the bar reads partly for 2 to 3). The pi0.5 line rests on 6 of the planned 15 checkpoints and the DP untrimmed line on 20 checkpoints where the paper benched 10, so both misses carry that caveat.
- **A2: not proven.** The across-policy rho is not defined in the protocol (BARS.md readback), and the worker did not invent a definition.
- Baseline: the training-budget rank alone gives rho +0.90 (ACT), +0.70 (SmolVLA), +0.50 (DP trimmed), +0.45 (DP untrimmed), +0.88 (pi0.5) against success, so error tracks budget; the table does not separate the two.
- Deviations (PROTOCOL §7): stride 5 for SmolVLA, DP and pi0.5 (ACT stride 1); DP untrimmed 20 checkpoints; pi0.5 6 checkpoints, step 6000 only, vast cost 4.135 USD against the 4 USD cap.
- Caveat: demo-based validation cannot see initiation failures (2611.00283 reports the arm never leaving rest in 96 % of Diffusion Policy rollouts on untrimmed demos, 47 % for SmolVLA), so open-loop error is never written as a success proxy.
- Part A step 4 (transfer to our own policies) was not run.
