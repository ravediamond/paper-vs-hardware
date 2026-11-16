# Register draft: VLA-FAIL (arXiv 2606.21386), WS-246

Source of every number: `projects/vla-fail/RESULT.md`, which cites `projects/vla-fail/results/score.json`. Tested
offline only. ACC and LLMD come from a replay of `smolvla_iter0` replanned every 10 frames, not from the deployed
chunks.

**Paper's claim: partly tested.** **On this rig: does not help** as an OR fusion of ACC and LLMD. LLMD alone ranks
failures above successes, while ACC alone scores below chance.

| # | sujet | relation | objet | métrique | conditions |
|---|---|---|---|---|---|
| 1 | ACC + LLMD (OR of ranks) | detects | episode failure | AUROC 0.5627 (CI 0.3823 to 0.7291), bar 0.75: fail | SO-101 bowls rollouts @ bad1c8ea, 47 eval eps (25 F / 22 S), replay of smolvla_iter0, k = 10 |
| 2 | ACC + LLMD, conformal 5 % | false alarms on | held-out successes | FPR 0.1818 (4 / 22), bar 10 %: fail | 22 calibration successes, seed 0 |
| 3 | ACC + LLMD | beats | joint-velocity stall rule | ΔAUROC 0.3891 (CI 0.1391 to 0.6148): pass | stall rule AUROC 0.1736 (below chance, stall_deg_s 0.0) |
| 4 | ACC + LLMD | does not beat | elapsed time | ΔAUROC −0.0555 (CI −0.2894 to 0.1701) | same 47 eps |
| 5 | LLMD alone | detects | episode failure | AUROC 0.8127 (CI 0.6667 to 0.9304) | fit on 5908 frames of so101_bowls_all_trimmed @ 4e5c6fd |
| 6 | ACC alone | detects | episode failure | AUROC 0.3655 (CI 0.2091 to 0.5301) | joint-space ACC (deviation 1), chunks deployed open-loop |
| 7 | LLMD feature + Mahalanobis | costs | Orin NX MAXN_SUPER time per replan | 481.69 + 47.54 ms median | 223 replans, 3 eps, `runs/WS-246/timing/roll/meta.json` |

Paper goal and method claims (page numbers from protocol §3b):
- Goal (failure detection for VLAs with no failure data): claims 1, 2, 5.
- ACC as a failure signal (eq. 5, p5): claim 6. Joint-space ACC only, and the deployed policy does not overlap its
  chunks.
- LLMD as a failure signal (eq. 3, p4): claim 5.
- The OR fusion of both (eq. 7, p5): claims 1 and 2. On this rig the fusion scores below LLMD alone.
- The paper's AUCPR / AUCPDT on its own benchmarks: not tested here.
