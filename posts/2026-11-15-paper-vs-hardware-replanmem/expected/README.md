# replanmem: chunk-revision disagreement as an event detector (WS-249)

Source of every number: `projects/replanmem/results/result.json` (written by `score.py`, ledger `journal/workstack/runs/WS-249/ledger.jsonl`).
Protocol: `projects/replanmem/PROTOCOL.md` (frozen in 77034e0; deviations 1-2 in section 7).

## RESULT
G1 (ROC-AUC >= 0.85 for events): **fails**. Primary config H=1, K=8, pooled over 10 held-out bowls episodes (172-181), gripper events only:
AUC 0.725, 95 % bootstrap CI [0.677, 0.765] (2,000 resamples over episodes, seed 0). The whole CI is below the bar.

| score (H1, K8) | AUC |
|---|---|
| chunk-revision disagreement | 0.725 |
| frame-difference magnitude | 0.515 |
| elapsed-time / length null | 0.447 |
| uniform random | 0.510 |

Secondary (exploratory): H4 K8 0.720; H1 K50 0.621; H4 K50 0.660. Per type (H1 K8): close 0.707, open 0.775.

Caveats: the memory benefit itself is closed-loop and not tested here. Object-in-bowl is not derivable from state, so gripper events only.
`smolvla_iter0` was trained on all 182 bowls episodes including these 10 (in-sample replay, WS-167 notes), so the number is if anything optimistic.
Demo replay is open loop; it cannot show initiation failures.
