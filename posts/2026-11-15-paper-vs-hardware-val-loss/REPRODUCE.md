# Reproduce

Split: not stated in this folder ([SPLITS.md](../../SPLITS.md)); the released checkpoints are scored on a hold-out of the dataset they name (`dataset_sha` in `data/err_*.csv`), no training here.

## L0: check the numbers (seconds, CPU)

```bash
python3 -I l0_check.py
```
Needs numpy. It reruns `scripts/analyze.py` on the five hold-out error files (`data/err_act.csv`, `err_smolvla.csv`, `err_dp_trim.csv`, `err_dp_untrim.csv`, `err_pi05.csv`: one row per checkpoint, 62 checkpoints in all)
and the per-budget success rates of the paper (`data/paper_success.csv`): the Spearman rho of hold-out error against success per line, its bootstrap interval over checkpoints (2,000 resamples, seed 0), the gap
to the paper's rho and the training-budget baseline. The table must equal `expected/rho_all.md` character for character, and `expected/summary.json` must agree with it. Expected: every line `ok`, last line `L0 PASS`.

## L1: rescore the checkpoints

A GPU (the published run used a rented one, `pi0.5` cost 4.135 USD, `PROTOCOL.md` section 7). `scripts/remote.sh` is the launcher as it ran: it installs `lerobot[pi,dataset]==0.7.0` and `transformers==5.22.2`
in a Python 3.12 venv, downloads each released checkpoint (`fysical/so101ball_*`, revision in the `model_sha` column of the error files) and the dataset (`dataset_sha`), and `scripts/score.py` writes one row per checkpoint
(stride 1 for ACT, 5 for the others). Then `python3 -I scripts/analyze.py out/rho.md data/err_*.csv`. Not run on the Orin (class SKIP: 20 checkpoints per line, several GB each).
Tolerance: a rerun's error differs in the last digits; the rho of each line inside its published interval.

## L2

Not applicable: offline only; open-loop error is not a success proxy.
