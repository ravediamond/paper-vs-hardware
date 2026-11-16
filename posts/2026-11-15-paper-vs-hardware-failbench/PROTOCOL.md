# PROTOCOL: WS-245 FailBench (2609.03611), part C

Frozen before any number. Written in WS-242 on 2026-11-12. Status: confirmed by the owner go WS-242, 2026-11-12 (WS-242 result in journal/workstack/QUEUE.md; bars unchanged).
Source of every bar: journal/prompts/2026-11-12_offline_sprint.md, Part C. A bar not confirmed by the owner is not a bar.
Tested offline only: no arm, no teleop, no new recording. Cap $5. Timing window: -.

## 1. Question
Are robot-specific judges worse than their base VLM at outcome judgement, and does cropping help?

## 2. Data
FACTS `rollouts` (69, all) + ArmnetBench subset (FACTS `armnetbench`) balanced 50/50 by outcome, n = 400, seeded sample list committed before scoring; views top and wrist. Pinned revisions come from data/FACTS.json (keys above) and are copied here by the run step before scoring.
Standing caveat printed in RESULT: demo-based validation cannot see initiation failures (journal/papers/offline-sprint-2026-11/CANDIDATES.md), so open-loop error is never written as a success proxy.

## 3. Metric and statistics
Unit of resampling: balanced accuracy, McNemar on fixes / breaks, paired bootstrap of the BA difference. Statistics as the rig does it: episode-level bootstrap, 2,000 resamples, seed 0; AUROC with its CI; balanced accuracy; Wilson for proportions; identity / length null always reported (elapsed time is a strong failure baseline on this rig, WS-085) [prompt, Shared facts].
Paper values (equations with page numbers, reported numbers, prompt recipes) are extracted by the `reader` subagent from the library PDF, re-checked row by row, and written to projects/failbench/PAPER_FACTS.md before scoring; this fills the method, it changes no bar.

## 4. Baselines
Identity / length null and elapsed time always reported, same-set comparisons only. Part baselines are in the part text in section 5.

## 5. Part text and bars (verbatim from the prompt)
## Part C: WS-245 · FailBench (2609.03611): are robot-specific judges worse than their base VLM, and does cropping help?

Slug `failbench`. Data: `rollouts` (69, all) and an ArmnetBench subset balanced 50/50 by outcome, n fixed in the
protocol at 400 (seeded sample, list committed before scoring). Views: top and wrist. Use FailBench's prompt recipe
(from their release or the paper's appendix, quoted in the protocol).

1. Detectors: Qwen3-VL-4B-Instruct (Orin, 4-bit), Qwen3-VL-8B-Instruct and RoboReward-8B (vast, cap $5, same prompt).
   Gemini is out (no external API spending in this sprint).
2. Crop pipeline as the paper: the base VLM proposes the outcome box from 4 frames; crop the top camera; wrist whole.
3. Metrics: balanced accuracy with CI, McNemar on fixes / breaks; null baselines always-success / always-failure (0.50)
   and elapsed time (WS-085 method, threshold fit on a separate fold).

**Bars.** C1: RoboReward-8B scores ≥ 0.03 BA below Qwen3-VL-8B-Instruct (CI of the paired difference below 0). C2: the
crop raises the best open model by ≥ 0.02 BA (paired CI above 0). C3 (rig line): does the best judge beat elapsed time?
Report it whatever C1 and C2 say. Minimum n per class written in the protocol before scoring.

## 5b. Bars alone (proposed 2026-11-12, research report)
**Bars.** C1: RoboReward-8B scores ≥ 0.03 BA below Qwen3-VL-8B-Instruct (CI of the paired difference below 0). C2: the
crop raises the best open model by ≥ 0.02 BA (paired CI above 0). C3 (rig line): does the best judge beat elapsed time?
Report it whatever C1 and C2 say. Minimum n per class written in the protocol before scoring.
Each bar is pass / fail / not proven; the claim is "not tested here" where the part text says so.

## 6. Checks before numbers
Two episodes through the full pipeline with shapes printed; one hand-computed example per metric (projects/offline-sprint/kit tests); the 400-sample list is committed and its class counts printed; minimum n per class written in the protocol before scoring. Shared facts (counts, revisions) printed by command from data/FACTS.json in the same turn.

## 7. Deviations
D1 (2026-11-13). The 4B judge runs on the vast instance with the 8B judges, not on the Orin: the 4-bit 4B download would take free disk below the 10 GB floor. Same prompt, same cap ($5). Precision bf16, not 4-bit.
D2 (2026-11-13). The paper gives no prompt text and no box format (PAPER_FACTS.md rows 1-2; authors' prompts are in their release, not reachable offline). The prompt and the localizer prompt are ours (projects/failbench/judge.py), asking the paper's binary question. Frames: 16 top + 16 wrist evenly spaced stills (32, as the paper's non-video input), at most 448x448 px each; box in 0-1000 coordinates, no padding, native cut, unparsed box falls back to the whole frame and is counted.
D3 (2026-11-13). Both views go in one prompt, so "views averaged" (7b) has no meaning; best open model = highest BA on the 69-set, whole-frame. Crop localizer = the judge's own base VLM (Qwen3-VL-4B / 8B-Instruct); RoboReward-8B uses the boxes of Qwen3-VL-8B-Instruct. Score = log P(Success) - log P(Failure), prediction at 0.

D4 (2026-11-13). Pipeline check found the box parser read the '2' of "bbox_2d" as a coordinate; parser fixed (first bracketed 4-number list) and the run restarted from scratch; no number from the first attempt is used.
D5 (2026-11-13). The first full run stopped at the time limit in the 4B judge (runs/WS-245 ctl exit 124, 360 of 469 episodes) and its partial output was not fetched; the 4B judge was rerun alone on a second instance with the same script and manifest. Total vast spend about 2.2 USD of the 5 USD cap (credit 8.418 before, see runs/WS-245/launch*.log).

## 7b. Open fields and readback points, resolved by the owner go WS-242
Source: journal/papers/offline-sprint-2026-11/BARS.md, "Recommended resolutions", confirmed by `go WS-242` (journal/workstack/GO.txt). Global: CI = 95 % percentile bootstrap, 10,000 resamples, paired by episode where the comparison is paired; "not proven" = the CI straddles the bar; a bar quoting a point estimate uses the point estimate; "unclear" follows the site rule (under 20 positive cases or an open confound).
Part C: minimum 20 per class for the ArmnetBench subset; elapsed-time threshold fit on folds by thirds; best open model = highest BA on the 69-set, views averaged; "beat" (C3) margin 0.01; 400-sample seed 0.

## 8. Exploratory
Anything chosen after seeing data is labelled exploratory in RESULT. Nothing is exploratory at freeze.
