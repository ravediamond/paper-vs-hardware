# Execution on a $200 arm: servo settle band and command–follower gap (2026-11-01)

C1: does the SO-101 follower settle inside a band that smoothing corrections fall into? Settle band ≥ 0.3° (CI) on 1 of
5 joints: **not sub-servo**. C2: do failed rollouts track their commands worse? Gripper gap failures / successes 0.77
(CI 0.64–1.06): **not seen**. Normalised command–execution residual of the SO-101: 18.9 % over 69 rollouts (13.8 %
leader vs follower in 182 demos), against 32.9–35.0 % reported for AgileX Piper arms (arXiv 2609.37334).


Split: none; uses the policy-rollout dataset, not the demonstrations ([SPLITS.md](../../SPLITS.md))