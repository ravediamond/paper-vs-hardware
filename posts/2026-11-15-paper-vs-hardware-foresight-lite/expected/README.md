# Foresight-lite (2606.23085): LeWM vs V-JEPA 2 vs DINOv3 features for failure detection (WS-251, part I)

Protocol: `PROTOCOL.md` (frozen at 77034e04; §2 revisions and §7 deviations 1-2 in 746d3e92). Bar resolutions: `journal/papers/offline-sprint-2026-11/BARS.md` (commit 28af116c), confirmed by the owner's `go WS-242`. Numbers: `results/scores.json` (key `summary`), `results/armnet_scores.json` (key `summary`), `results/latency.json`. Offline only, $0, no vast used.

Standing caveat: demo-based validation cannot see initiation failures (`journal/papers/offline-sprint-2026-11/CANDIDATES.md`), so open-loop error is never written as a success proxy.

## RESULT (own 69 rollouts)

n = 69 episodes, 25 failures, 44 successes (`results/scores.json` summary.n_*). AUROC with 95 % percentile bootstrap CI, 10,000 resamples paired by episode, seed 0.

| bar | verdict | evidence |
|---|---|---|
| I1: LeWM detector AUROC within 0.05 of V-JEPA 2 (one-sided) | **not proven** | V-JEPA 2 − LeWM = −0.003, CI [−0.173, 0.164] straddles 0.05 (summary.I1) |
| I2: LeWM per-step latency on the Orin ≥ 5× lower (head only, maxn) | **fail** | head median 0.265 ms (LeWM, 192-d) vs 0.258 ms (V-JEPA 2, 2048-d), ratio 0.97 (`results/latency.json`, MAXN_SUPER, 2,000 calls, batch 1) |
| I3 (rig line): any detector vs elapsed time | DINOv3 above elapsed; LeWM and V-JEPA 2 not separated | AUROC − elapsed: DINOv3 +0.281 [0.125, 0.441]; LeWM +0.105 [−0.084, 0.297]; V-JEPA 2 +0.102 [−0.087, 0.295] (summary.I3) |

| feature | AUROC [CI] | balanced acc. | false alarms on successes |
|---|---|---|---|
| LeWM W1 latent (192-d) | 0.709 [0.579, 0.830] | 0.662 | 0.636 |
| V-JEPA 2 encoder (2 cams, 2048-d) | 0.706 [0.574, 0.829] | 0.673 | 0.614 |
| DINOv3 vits16 (2 cams, 768-d) | 0.885 [0.795, 0.958] | 0.602 | 0.795 |
| elapsed time (episode length) | 0.604 [0.467, 0.733] | — | — |

Balanced accuracy and false-alarm rates are point values; their Wilson intervals (PROTOCOL §3) were not computed. Audit: `AUDIT.md` (I1 and I3 uncertain only in scope, 69 rollouts without ArmnetBench, PROTOCOL §7 deviation 3; I2 valid).

Reading. On these 69 rollouts LeWM and V-JEPA 2 land on the same AUROC (0.709 vs 0.706), but the interval is too wide for I1 to pass: with 25 failures the paired CI spans 0.34. DINOv3 is the only feature whose AUROC sits above elapsed time. At the conformal threshold (α = 0.10) all three raise alarms on most successful episodes (0.61 to 0.80), so none of them is usable as a stop signal here.

I2 fails because the resolution measures the head alone: a 256-unit MLP at batch 1 is bound by CUDA launch cost, so input width does not change its time (0.258 to 0.265 ms for all three). The encoder cost, which is where the features differ, is outside the bar. For context only (exploratory, not a bar): extracting episode 68 (602 frames) took 39.5 s with V-JEPA 2 and 12.6 s with DINOv3 (`journal/workstack/runs/WS-251/extract_vjepa2.log`, `extract_dinov3.log`, last lines); LeWM latents were reused from WS-196 and their encoder was not timed here.

## Setup
- Data: `ravediamond/so101-bowls-policy-rollouts` @ bad1c8ea (69 episodes); folds `folds.json`, 9 leave-one-policy-out folds, committed before training (746d3e92).
- Features: (a) V-JEPA 2 vitl-fpc64-256 encoder, mean-pooled 2-frame clip per camera; the AC predictor is not released, so it is not used (deviation 2). (b) LeWM `w1_checkpoint` d0336db6 latent `z_clean` from WS-196 (strict load); the predicted next latent was not used, as BARS.md fixes the latent feature for I1. (c) DINOv3 vits16 pooler per camera.
- Head (BARS.md): two-layer MLP, hidden 256, dropout 0.1, Adam 1e-4, L2 1e-2, batch 512, 300 epochs, trained on outcome labels. Episode score = max over steps of the head output.
- Conformal threshold: α = 0.10 (paper, real-robot); calibration set = 1/8 of the non-test episodes, drawn from successes. Our choice, not stated in the paper: the per-step band uses the standard deviation over calibration successes.
- Elapsed-time baseline: episode length up to `reset_start`.
- Paper values used: `PAPER_FACTS.md`.

## ArmnetBench (2,099 rollouts, LeWM and DINOv3 only)

Data `ArmnetBench` @ 1db69c82, 7 policy-type folds from `folds.json` (teleop excluded), features streamed per PROTOCOL §7 deviation 4 (cameras front + wrist, end = T). n = 2,099 episodes: 1,584 failures (52 of them `suboptimal`, counted as failure) and 515 successes (`results/armnet_scores.json` summary.n_*). Same head, threshold and bootstrap as above (10,000 resamples, seed 0). Run log: `journal/workstack/runs/WS-251/armnet_score.log` (exit 0, 2026-11-15 02:22).

| feature | AUROC [CI] | balanced acc. | false alarms on successes |
|---|---|---|---|
| LeWM W1 latent (192-d, front + wrist) | 0.499 [0.470, 0.527] | 0.542 | 0.140 |
| DINOv3 vits16 (2 cams, 768-d) | 0.789 [0.766, 0.811] | 0.770 | 0.188 |
| elapsed time (episode length T) | 0.937 [0.923, 0.950] | — | — |

| bar | verdict on ArmnetBench | evidence |
|---|---|---|
| I1 | not tested | V-JEPA 2 features (4.13 GB) were not extracted; the owner chose `vjepa=skip` (journal/workstack/GO.txt line 32) |
| I2 | not applicable | head latency does not depend on the data set; the 69-rollout reading stands |
| I3 (rig line): any detector vs elapsed time | both below elapsed | AUROC − elapsed: DINOv3 −0.148 [−0.172, −0.125]; LeWM −0.438 [−0.467, −0.409] (summary.I3) |

Reading. On ArmnetBench, episode length alone separates failures from successes better than either learned detector, and the LeWM latent is at chance (CI contains 0.5). The W1 encoder was trained on our own rig, not on ArmnetBench scenes, so this is an out-of-domain reading of LeWM; DINOv3 is a general-purpose encoder and keeps an AUROC of 0.789. The I3 result on the 69 rollouts (DINOv3 above elapsed) is reversed here: elapsed time scores 0.604 on our rollouts and 0.937 on ArmnetBench, where failed episodes run longer (median length 482 frames vs 220 for successes, from `rows[*].end` in `results/armnet_scores.json`). Balanced accuracy and false-alarm rates are point values, as above.

## Not tested here
- V-JEPA 2 on ArmnetBench: its features need 4.13 GB, which did not fit above the 10 GB disk floor while the LeWM and DINOv3 features were held. The owner chose `go WS-251 vjepa=skip` (journal/workstack/GO.txt line 32), so I1 on ArmnetBench stays untested and the item is closed.
