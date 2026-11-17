# PROTOCOL: WS-281 latency-budget evaluation (Push-T, Orin NX)

Frozen before any number. Written 2026-11-16 in WS-281, step protocol. Offline, $0, no arm, no vast, no training.
Source of every bar: journal/prompts/2026-11-15_latency_budget_eval.md, Steps 1 and 2 (owner chat 2026-11-15, `go WS-281`).
Timing window: maxn (`ws power` line next to every latency number).
Source of the claim under test: a conference recap (read.corematter.com/p/corl-2026-recap) of Hang Zhao's CoRL 2026 keynote, not a paper. The only recap numbers used anywhere: RoboCasa success from over 60 % to 15-20 % under a 50-second deadline; GR00T 2 Turbo at 124 ms on Jetson AGX Thor, 68.6 % to 34.3 % on dexterous tasks.

## 1. Question
Does counting the Orin's inference time change which diffusion-policy row wins on Push-T, when the same weights run at 10, 25 and 100 denoising steps?

## 2. Data and setup
- Env: `gym_pusht` (present in image lerobot-jetson:public, checked 2026-11-16), LeRobot Push-T eval wrapper. Control period dt = 1 / fps of the env config (fps 10, so dt = 0.1 s; read from the env at run time and written to `results/latency.json`). Episode cap: the env's default max steps (300), unchanged in both conditions, so the deadline in simulated seconds is identical.
- Seeds: 50 start seeds, 1000 to 1049 (episode i uses seed 1000 + i for env reset and for the policy's noise generator). The same 50 seeds in every row and both conditions; analysis is paired by seed.
- Rows (order fixed here, cheapest first):
  - R10: `lerobot/diffusion_pusht`, 10 denoising steps, DDIM scheduler (same betas, same trained weights).
  - R25: same weights, 25 steps, DDIM.
  - R100: same weights, 100 steps, the checkpoint's native scheduler (DDPM). This row also carries the sanity check (Section 6).
  - Optional R-c1 and R-c8: WS-254's context-1 and context-8 diffusion models at their default horizon, only if their checkpoint files exist on disk when step run starts (on 2026-11-16 `~/scratch/WS-254/vast_run/results` holds only `ctl` and `out`; the first run kept no checkpoints, per `ws show WS-254`). If absent: skipped, one line in the result, no training.
  - Exploratory only, outside L1 and L2: R100-DDIM (100 steps with DDIM), to separate the scheduler from the step count. Reported as its own line, never in the ordering.
- Revisions (repo @ commit) of the checkpoint and of gym_pusht are written to `results/env.json` before the first episode.

## 3. Conditions
(a) Frozen: the env waits for the policy (standard LeRobot eval, chunk of n_action_steps executed per inference).
(b) Real time: delay convention of RTC (arXiv 2506.07339, Section "Simulated Benchmark": the env keeps stepping on the previous chunk while the new one is computed). Per row, d = ceil(latency_p50 / dt), with latency_p50 the row's own Orin p50 from `results/latency.json`; d is at least 1.
Real-time loop, fixed here:
1. Inference k starts at control step t_k with the observation of step t_k. t_0 = 0; t_(k+1) = t_k + max(s, d), where s = n_action_steps of the checkpoint (inference restarts when the executing chunk has used s steps, but never before the previous inference has finished).
2. The chunk of inference k becomes active at step t_k + d. At control step t the env executes action index (t - t_j) of the most recent active chunk j (the chunk's first d actions are stale and are the ones skipped by time passing).
3. If the index runs past the end of that chunk, the last action of the chunk is repeated (Push-T uses target-position actions, so this holds position).
4. Before the first chunk is active (steps 0 to d - 1) the agent holds its start position (action = initial agent position).
Frozen is the same loop with d = 0.

## 4. Metric
- Success: the env's success flag at any step of the episode; success rate with 95 % Wilson interval per row and condition.
- Secondary (descriptive): mean max coverage; time to success in simulated seconds (step / fps, successful episodes only, median and mean).
- Pairing: by seed (50 pairs per comparison). Exact McNemar (two-sided, binomial on the discordant pairs) for paired differences between two rows within a condition. Paired bootstrap for Real minus Frozen within a row: 2,000 resamples, seed 0, unit of resampling = the seed, percentile 95 % interval.
- Rows' latency: ms per chunk p50 and p99 over 200 timed calls after 20 warm-up calls, with CUDA synchronize, batch 1, full predict-chunk path (normalisation, denoising loop), peak GPU memory; one `ws power` line written next to each row's number. A line labelled quiet marks that timing quiet: kept, labelled, never mixed with MAXN_SUPER numbers; Real-time rows then use only a MAXN_SUPER timing, or the item stops at waiting-owner for a window.

## 5. Bars (written before numbers)
- **L1 (the CoRL claim, "counting inference time changes rankings").** Pass if the ordering of the rows by success differs between Frozen and Real time, and at least one reversed pair has a Real-time paired difference of 10 points or more with exact McNemar p < 0.05 on the 50 paired seeds. Reversal without significance = "order changed, not shown at n = 50". No reversal = "rankings held on this rig". (prompt, Step 1)
- **L2 (size of the drop).** For each row, Real time minus Frozen with a paired bootstrap 95 % CI. "Latency matters on the Orin" if any row drops 15 points or more with the CI excluding 0. (prompt, Step 1)
- **L3 (budget sweet spot, descriptive, no bar).** Success vs denoising steps in both conditions on one plot. (prompt, Step 1)
Definitions fixed here (wording only, no threshold): the ordering is over the rows in L1 (R10, R25, R100, plus R-c1 and R-c8 if present); a pair is "reversed" when row A is strictly above row B in one condition and strictly below it in the other (ties are not reversals); "Real-time paired difference of 10 points or more" is the absolute success difference of the reversed pair in the Real-time condition. The ordering over R10, R25, R100 alone is also reported, descriptively.
What the post says: pass = "counting inference time reordered the policies on the Orin"; reversal without significance = "order changed, not shown at n = 50"; no reversal = "rankings held on this rig: the Orin is fast enough for Push-T at this chunk size", which is a result. L2 is stated with its numbers either way.
Real robot: not tested here. WS-280 point 10 (time to success under a frozen deadline) carries the same test on the SO-101.

## 6. Checks before numbers
1. Two episodes per condition on R100 run end to end; shapes of observation, chunk and action printed; the Real-time loop of Section 3 checked against a hand-computed schedule for d = 3 and s = 8 (t_k = 0, 8, 16; chunk k active from t_k + 3; index at t = 11 in chunk 1 is 3), written to `results/check_schedule.txt`.
2. Frozen sanity: one Frozen row (R100) must land within 10 points of the checkpoint's model-card success on Push-T (card value and its source path written to `results/sanity.json` before the 50-seed run). If not, stop as `blocked` with the gap; no other row is run.
3. Same seed gives the same Frozen episode twice (determinism of seed and noise generator) on 2 episodes.

## 6b. Clarifications from the read-back (wording only, no threshold touched)
- Optional rows: the set of rows is fixed at the start of step run by a file check and written to `results/env.json` before any episode; no multiplicity correction is applied to L1 or L2 ("any row", "any pair"), and the post says so.
- L1 outcomes: a reversal that meets only one of the two conditions (10 points, p < 0.05) reads "order changed, not shown at n = 50". At n = 50 the exact McNemar test needs about 6 to 0 discordant pairs in one direction, so the 10-point condition is not the binding one; the post says so.
- Ties: the ordering is by success count; ties are kept as ties; a tie in one condition that becomes strict in the other is not a reversal.
- L2: "drops 15 points or more" is the point estimate of Real minus Frozen at or below -15 points, and the bootstrap interval upper end below 0 (an end exactly 0 does not exclude 0). Percentile method: numpy percentile 2.5 and 97.5, `numpy.random.default_rng(0)`. A row that does not drop 15 points gets no label, only its numbers.
- d uses the row's p50 as written in `results/latency.json` (float ms, numpy median); d = ceil(p50 / (1000 dt)). p99 is reported, not used. "maxn" and MAXN_SUPER are the same mode. If every row has d = 1, the post says the delay was one control step.
- Chunk indexing: index 0 is the first action the checkpoint would execute after its observation steps (the LeRobot slice starting at n_obs_steps - 1); the chunk's usable length is horizon - n_obs_steps + 1; s = n_action_steps of the checkpoint (8 for lerobot/diffusion_pusht), read from its config and written to `results/env.json`. Frozen executes indices 0 to s - 1 of each chunk.
- Noise: the policy generator is seeded once per episode with 1000 + i and shared across no rows; Frozen and Real time therefore draw different noise after the first inference, which is part of the comparison.
- Episodes end at the first success or at the cap; time to success = (step index + 1) / fps.
- Sanity order: R100 Frozen is the first 50-seed run. If the model card gives no Push-T success figure, stop as `blocked` with that gap. "Within 10 points" is absolute.
- Determinism check 6.3 compares the action sequences (tolerance 1e-4) and the success flags; a failure of 6.1 or 6.3 stops the run as `blocked` with the diff.
- Quiet timing: if the only timing available is quiet-labelled, step run stops at `waiting-owner` (needs: a MAXN window); nothing mixes.

## 7. Deviations
- 2026-11-16, before any success number: the image lerobot-jetson:0.7.0-jp6.2 lists pymunk 6.11.1 but its compiled module `pymunk._chipmunk` is missing, so gym_pusht cannot import. The same version, pymunk 6.11.1, is pip-installed with `--no-deps` into `~/scratch/WS-281/site` and put on PYTHONPATH; the image is unchanged. No bar, row, seed or rule is touched.
- Same date: the checkpoint has no processor files (only the 2022-style buffers inside `model.safetensors`), so normalisation is read from those buffers (min-max for state and action, mean-std for the image) in `lb.py`, not through LeRobot's processor pipeline. The chunk is the full usable slice (indices n_obs_steps - 1 to horizon - 1, 15 actions), as in section 6b.

## 8. Exploratory
R100-DDIM; the core-three-only ordering; the time-to-success medians; anything chosen after data, labelled so in the post.
