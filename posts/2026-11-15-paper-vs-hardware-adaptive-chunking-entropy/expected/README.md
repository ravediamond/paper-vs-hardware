# WS-250 adaptive chunking: SmolVLA cross-attention entropy vs action error

Result: H1 fail. Partial Spearman (entropy vs L1 error, controlling for horizon index) = 0.046, 95 % episode-bootstrap CI [-0.016, 0.111] (10 episodes, 68 chunks, 3,144 chunk positions; runs/WS-250/result.json). The bar was point estimate >= 0.3 with CI above 0. The success-rate claim is not tested (needs the arm).

| Quantity | Value (runs/WS-250/result.json) |
|---|---|
| partial Spearman, entropy vs error given horizon | 0.046 |
| plain Spearman, entropy vs error | 0.134 |
| Spearman, horizon vs error (baseline) | 0.237 |
| Spearman, horizon vs entropy | 0.394 |
| paper's reported plain / partial (pi0.5, PAPER_FACTS.md) | 0.432 / 0.214 (Pearson) |

Setup. Checkpoint smolvla_iter0 (revision in data/FACTS.json), episodes 172-181 of so101_bowls_all_trimmed. One chunk per 50 frames (stride = n_action_steps from the checkpoint config; the paper gives no stride). Entropy follows the paper's Eq.1-2: head-mean attention of the expert queries over the prefix keys in each cross-attention layer (the 8 odd layers of 16; the even layers are self-attention), summed over layers, renormalised, natural-log entropy over the 139 keys, last of 10 denoising steps. L1 is the mean over the 6 action dims, which does not change a rank correlation. Scripts: entropy_error.py, analyze.py; log runs/WS-250/full.log.

Caveats. This checkpoint was trained on all 182 episodes of so101_bowls_all, so the 10 "held-out" episodes are in-sample. Demo-based validation cannot see initiation failures, so open-loop error is not a success proxy. The key-count differs from the paper's 968 (SmolVLA has 139 prefix keys) and SmolVLA's head count and layer pattern differ from pi0.5's; the paper's all-layer sum is applied to the cross-attention layers only.
