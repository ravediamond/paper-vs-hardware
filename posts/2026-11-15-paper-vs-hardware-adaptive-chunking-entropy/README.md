# Adaptive chunking (entropy) (arXiv 2609.00908), WS-250

Numbers behind the post `2026-11-15-paper-vs-hardware-adaptive-chunking-entropy` on the Shisso site. `expected/summary.json` holds the values the post and its plot cite; the other files in `expected/` are the result files of the work repo they come from (`RESULT.md` or `README.md`, the raw JSON where one exists). `PROTOCOL.md` is the frozen protocol, where the item has one.
Cost: $0 for the Orin NX work; any rented GPU cost is in the work repo logs for WS-250. Attempts are counted in the work repo run log.
Offline only: no arm, and open-loop error is not a success proxy.


Split: index split, episodes 0 to 171 / 172 to 181 ([SPLITS.md](../../SPLITS.md)). The 10 held-out episodes share their layouts with the training episodes, so this measures generalisation within seen layouts.

Baseline smolvla_iter0 was trained on all 182 episodes; its number on this split is in-sample.