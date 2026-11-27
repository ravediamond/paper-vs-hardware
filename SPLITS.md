# Splits of the bowls dataset

All offline numbers in this repository that use the bowls demonstrations use the public dataset
[`ravediamond/so101_bowls_all_trimmed`](https://huggingface.co/datasets/ravediamond/so101_bowls_all_trimmed)
at revision `4e5c6fda8dc5ce2252214bc086181d3df8b594b0` (182 episodes, 61,462 frames, 30 fps), except where a row below
says otherwise. Several posts use different splits of the same 182 episodes. This page lists them, says which folder
uses which, and says which baselines saw the held-out episodes.

**For new work use the layout split (A).** WS-320 freezes it as the benchmark split.

Per-episode metadata (task, layout, bowl positions, length, membership in each split) is in
[`data/so101_bowls_all_trimmed/episodes.csv`](data/so101_bowls_all_trimmed/episodes.csv), built by
[`build_episodes.py`](data/so101_bowls_all_trimmed/build_episodes.py).

## The four definitions

| name | files | train | held out | rule |
|---|---|---|---|---|
| A. layout split | [`split_layout_157_25.json`](data/so101_bowls_all_trimmed/split_layout_157_25.json) | 157 episodes | 25 episodes on 5 layouts that no training episode has | seed 1234, whole layouts until at least 10 % of episodes |
| B. index split | [`split_index_172_10.json`](data/so101_bowls_all_trimmed/split_index_172_10.json), [`split_index_heldout10.json`](data/so101_bowls_all_trimmed/split_index_heldout10.json), [`split_quarter_seed0.json`](data/so101_bowls_all_trimmed/split_quarter_seed0.json) | episodes 0 to 171 (172) | episodes 172 to 181 (10) | recording order; `quarter_seed0` is 43 of the 172 (numpy `default_rng(0)`) |
| C. G15 dev / test | `posts/2026-10-31-paper-vs-hardware-remora-readout/expected/g15_split.json` | 35 dev | 34 test | split of the 69 policy rollouts (`ravediamond/so101-bowls-policy-rollouts`), ids 0 to 68; not a split of the 182 demonstrations |
| D. none | no file | all 182 | the same 182 | offline numbers computed on training data |

Notes:

- The file `split_layout_157_25.json` is byte-identical to `posts/2026-10-23-paper-vs-hardware-d-jepa/scripts/split.json`
  (sha256 `22a469b4209fc67f4a0784327ca4da91c9e8c2ea9d3603d0abc1a6da660f58dd`).
  Scripts that cite `projects/vla-jepa-world-model/wm_train/split.json` mean this file.
- Split C was made for the rollouts. Its ids 0 to 68 are rollout ids, not demonstration ids, so `episodes.csv` has no column for it.
- Split B is not a held-out-layout split. Of the 10 held-out episodes (172 to 181, on layouts 0, 10, 2, 6, 2, 13, 18, 1,
  4, 0), all 10 layouts also occur in the 172 training episodes, and 9 of the 10 (task, layout) pairs do. It measures
  generalisation within layouts that were seen in training. Source: `episodes.csv`.
- Split A: 5 validation layouts with 15 + 10 episodes and 157 training episodes (75 + 82) of the two tasks; none of the 5
  layouts occurs in the training episodes.

## What the data covers

| | |
|---|---|
| tasks | 2: "Put the blue bowl in the pink bowl." (90 episodes), "Put the pink bowl in the blue bowl." (92 episodes) |
| bowl colours | blue and pink only; no out-of-distribution colour exists in the dataset. A green bowl existed on the rig and is not in the dataset (owner, 2026-11-26) |
| layouts | 30 distinct bowl placements (column `layout`, label in `layout_label`) |
| other datasets used | `ravediamond/so101-bowls-h264-224` (a transcode of the same episodes, world-model posts), `ravediamond/so101-bowls-policy-rollouts` @ `bad1c8ea363789f5f55f9098e775f7361a0f019f` (69 policy rollouts, rollout posts) |

## Which folder uses which split

Split: A = layout, B = index, C = G15, D = none (training data), `rollouts` = the policy-rollout dataset, `n/a` = latency
or arm work without an offline split, `not stated` = the folder does not say. The evidence list is in
`runs/WS-319/split_evidence.txt` of the research repository.

| folder | split |
|---|---|
| 2026-09-09-lerobot-jetson-container | n/a |
| 2026-09-29-three-policies-so101 | n/a (arm) |
| 2026-10-06-twelve-vlas-orin | n/a |
| 2026-10-12-act-vlacpp-port | n/a |
| 2026-10-14-g6-progress-latents | A |
| 2026-10-17-g10-outcome-readout | rollouts |
| 2026-10-19-six-monitors-w1 | C |
| 2026-10-20-flora-rewarder-input-format | not stated |
| 2026-10-22-voided-gates | not stated |
| 2026-10-23-paper-vs-hardware-contactguard | C |
| 2026-10-23-paper-vs-hardware-dino-wm | A |
| 2026-10-23-paper-vs-hardware-d-jepa | A |
| 2026-10-23-paper-vs-hardware-leworldmodel | A |
| 2026-10-23-paper-vs-hardware-reap | C |
| 2026-10-23-paper-vs-hardware-reki | rollouts |
| 2026-10-23-paper-vs-hardware-robojepa | A |
| 2026-10-23-paper-vs-hardware-robometer | rollouts |
| 2026-10-23-paper-vs-hardware-smolvla | n/a (arm) |
| 2026-10-23-paper-vs-hardware-turbovla | A |
| 2026-10-23-paper-vs-hardware-vla-jepa | D |
| 2026-10-25-vla-chunk-boundary-jumps | not stated |
| 2026-10-26-vla-jepa-rope-compat | A |
| 2026-10-28-paper-vs-hardware-hwm | A |
| 2026-10-29-paper-vs-hardware-lejepa | A |
| 2026-10-29-paper-vs-hardware-surveyor | rollouts |
| 2026-10-29-vla-jepa-surprise-robot-day | n/a (arm) |
| 2026-10-30-paper-vs-hardware-adaptive-chunking | n/a |
| 2026-10-30-paper-vs-hardware-horizon-depth | n/a |
| 2026-10-30-paper-vs-hardware-pact | n/a |
| 2026-10-31-paper-vs-hardware-remora-readout | C |
| 2026-11-01-execution-gap | rollouts |
| 2026-11-01-race-diagnostic | not stated |
| 2026-11-01-topreward-vs-length | not stated |
| 2026-11-01-vla-corrector-zju | A |
| 2026-11-10-g05-claims-vs-so101 | not stated |
| 2026-11-11-paper-vs-hardware-gawm | B |
| 2026-11-11-paper-vs-hardware-la-jepa | B |
| 2026-11-12-paper-vs-hardware-optta | A |
| 2026-11-12-paper-vs-hardware-platonic-cameras | A |
| 2026-11-12-paper-vs-hardware-v-jepa-2-distillation | A |
| 2026-11-15-paper-vs-hardware-adaptive-chunking-entropy | B (episodes 172 to 181) |
| 2026-11-15-paper-vs-hardware-curewm | not stated |
| 2026-11-15-paper-vs-hardware-failbench | not stated |
| 2026-11-15-paper-vs-hardware-foresight-lite | not stated |
| 2026-11-15-paper-vs-hardware-freebar | rollouts |
| 2026-11-15-paper-vs-hardware-jetson-pi | A |
| 2026-11-15-paper-vs-hardware-replanmem | B (episodes 172 to 181) |
| 2026-11-15-paper-vs-hardware-topreward-v2 | not stated |
| 2026-11-15-paper-vs-hardware-val-loss | not stated |
| 2026-11-15-paper-vs-hardware-vla-fail | rollouts |

## Which baselines saw the held-out episodes

| baseline (name in the posts) | Hub id | trained on | in-sample on A and B |
|---|---|---|---|
| SmolVLA reference (`smolvla_iter0`, `smolvla-so101-bowls-020000`) | `ravediamond/smolvla_2026-09-24_14-34-40` | `ravediamond/so101_bowls_all`, all 182 episodes (`train_config.json`: `"episodes": null`) | yes |
| VLA-JEPA (`vla_jepa_so101_bowls_trimmed`, private) | `ravediamond/vla_jepa_so101_bowls_trimmed` | `so101_bowls_all_trimmed`, all 182 episodes, 12,000 steps | yes |
| ACT (`act_2026-09-24_12-19-31`, private) | `ravediamond/act_2026-09-24_12-19-31` | `ravediamond/so101_bowl_blue_in_pink`, 40,000 steps, one task | not the same data; not a baseline on these splits |

No baseline has been trained on a split yet; clean baselines on split A are planned (WS-320).

## Private artefacts that public posts cite

| artefact | cited by |
|---|---|
| `ravediamond/act_2026-09-24_12-19-31` (model) | 2026-10-12-act-vlacpp-port |
| `ravediamond/vla_jepa_so101_bowls_trimmed` (model, 61.6 GB) | 2026-10-23-paper-vs-hardware-vla-jepa, 2026-10-26-vla-jepa-rope-compat, 2026-10-29-vla-jepa-surprise-robot-day |
| `ravediamond/so101_bowls_all_relabeled` (dataset) | 2026-10-23-paper-vs-hardware-turbovla |

None of the three is needed to evaluate a new policy on split A.
