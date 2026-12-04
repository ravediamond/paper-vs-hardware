# Reproduce

Split: none; Push-T simulation with the released diffusion checkpoint, seeds 1000 to 1049, no dataset split ([SPLITS.md](../../SPLITS.md)).

## L0: check the numbers (seconds, CPU)

```bash
python3 -I l0_check.py
```
Needs numpy, scipy and matplotlib. It reruns `code/analyze.py` on the 300 episode rows (`expected/rows.jsonl`: 3 rows R10, R25, R100 times frozen and real-time, 50 seeds, plus the exploratory R100D) and the three latency files, and
compares all values of `expected/summary.json` (success per row, paired differences, McNemar tests, the order checks, the latency medians) with the recomputation; the file is reproduced bit for bit. It also
recounts the successes of every row from the episode rows. Expected: every line `ok`, last line `L0 PASS`.

## L1: rerun the evaluation

Orin NX 16 GB at MAXN_SUPER for the latency rows (`expected/power_lines.txt` has the power line before and after each), the LeRobot 0.7.0 container (`lerobot-jetson:0.7.0-jp6.2`, not the public image), `gym_pusht` 0.1.8, `pymunk` 6.11.1, checkpoint
`lerobot/diffusion_pusht` @ `84a7c23178445c6bbf7e1a884ff497017910f653`. `code/drive.sh` is the detached driver as it ran (checks, then the three latency rows, then the six evaluation rows of 50 episodes each; each `code/run_eval.py <row> <frozen|real>` call
is one row; wall-clock was not recorded), and `code/analyze.py <out dir>` writes the verdict. Its paths are those of the research repository: edit the top of the scripts. Class for the cold check: SKIP (needs the 0.7.0 image).
Tolerance: success counts inside the Wilson intervals of `expected/summary.json`; latency within 10 %.

## L2

Not applicable: simulation only.
