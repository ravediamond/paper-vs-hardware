# WS-252 RESULT: CureWM diagnostic on W1 (part J)

Source: runs/WS-252/curewm_result.json (script projects/curewm/run_curewm.py, rows runs/WS-252/curewm_rows.json). Latents: W1 z_clean of the 69 rollouts, ~/scratch/WS-196/h3_lat (WS-196 extraction).

| Quantity | W1 rollout | Copy-last-frame |
|---|---|---|
| Matching threshold (median NN distance of 44 successes, L2 on frame-0 latents) | 7.469 | same |
| Failures matched / unmatched (excluded) | 10 / 15 (of 25) | same |
| Anchor predictions scored | 204 | 204 |
| Failures whose predictions are mostly closer to the success future | 0 of 10 (Wilson 95 % CI 0.00 to 0.28) | 0 of 10 (0.00 to 0.28) |
| Anchor-level optimism rate | 0.015 (3 of 204) | 0.029 |
| Mean per-failure optimistic share, bootstrap CI (2,000, seed 0) | 0.014 (0.000 to 0.028) | 0.028 (0.010 to 0.048) |

**J1: fail.** Optimism rate 0 of 10 matched failures, well under 50 %: "confirmed on LeWM" is not supported; W1 predicts failing actions' futures as near the failure future. Repair claim (execution-verified counterfactuals): not tested.

Scope: 15 of 25 failures have no success within the frozen threshold, so the rate covers 10 failures. Demo-based validation cannot see initiation failures, so open-loop error is not a success proxy.

Exploratory interpretation choices (the protocol leaves them open, BARS.md "Readback ambiguities", item J): per-prediction unit = anchor (stride 25, context 3, horizon 25, as projects/optta/tta_w1.py); distance = mean over k=1..25 of L2 to time-aligned futures; episode call = more than half of its anchors optimistic; anchors need the success to run 25 frames past the anchor; frame-0 latent for matching. Not run: pytest of the kit (pytest in ~/venvs/optta broken); one episode's shapes (725x192 latents, 725x6 actions) and one row checked by eye. Paper facts (PAPER_FACTS.md) were not extracted, so the paper's diagnostic is not quoted.
