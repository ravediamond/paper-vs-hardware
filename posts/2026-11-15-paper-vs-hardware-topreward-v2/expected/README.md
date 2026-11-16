# topreward-v2 (WS-248, protocol 77034e04): result (F2 in bf16, see PROTOCOL.md section 7)
| bar | measure | n | verdict | source |
|---|---|---|---|---|
| F1 VOC >= 0.80, 8B, bowls successes | mean VOC 0.453 (95 % CI 0.393-0.514, 2,000 bootstrap, seed 0); median 0.455 | 44 | fail | results/voc_8b.json |
| paper reference | 0.942 (Qwen3-VL-8B, ManiRewardBench) | 497 | - | PAPER_FACTS.md |
| F2 Orin 4B within 0.05 of 8B AUROC | 4B 0.805 (CI 0.686-0.909) vs 8B 0.825 (0.702-0.927), delta -0.019, paired bootstrap CI -0.142 to 0.112 | 69 | pass on the point estimate; the CI does not exclude a 0.11 gap | results/f2.json |
| F2 4B VOC on successes | mean 0.494 (CI 0.406-0.574), median 0.521 | 44 | descriptive | results/f2.json |
| F3 elapsed time, own rollouts | AUROC 0.560 (CI 0.425-0.693), below both models here; WS-085 ArmnetBench 0.942 is cited, the 4B ArmnetBench score was not run | 69 | not proven on ArmnetBench | journal/papers/failure-monitors/topreward/RESULT.md |

VOC follows Eq. 2 (min-max of r_true over the 10 saved prefixes) and Eq. 4 (Spearman with prefix order), per episode. The protocol leaves the aggregation open; mean is the worker's choice and the median is reported beside it. The linear ramp scores 1.0 by construction.

F2 ran in bf16 on the Orin (deviation 1): 16.1 s per episode (runs/WS-248_f2/run.log), 0 scoring errors, the 8B AUROC reproduces the WS-085 0.825 on the same 69 episodes. The ArmnetBench half was not run (about 9 h).
