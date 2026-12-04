# Reproduce

Split: layout split, 157 train / 25 val ([SPLITS.md](../../SPLITS.md)); the alignment is measured on the 25 validation episodes (1,417 frames, every 6th raw frame).

## L0: check the numbers (seconds, CPU)

```bash
python3 -I l0_check.py
```
Standard library only. Expected: every line `ok`, last line `L0 PASS`. It recomputes from `expected/alignment.json` the three quantities
the verdict uses (a3 - a1, a3 - a4, a2 - a1) from the five ladder points, checks that each point lies inside its interval, and finds the two collapsed
top-camera models from their effective rank fractions (0.084 and 0.082, below the pre-registered 0.1). The five alignment values themselves are read,
not recomputed: the embeddings they come from are not in this repository.

`python3 scripts/test_align.py` runs the synthetic checks of the alignment code (numpy; run it without `-I`, it imports `align` from its own folder).

## L1: rerun the analysis

Not possible from the public files. `scripts/analyze.py` needs the embeddings of the eleven models (`(1417, 192)` each) and the models were trained on
rented GPUs (about 4 USD for phases 0 to 2 and 4.83 USD for phase 3, `RESULTS.md`); neither the weights nor the embeddings are published. Class for the cold check: SKIP, private artefact.
What a reader can rerun: the metric (`scripts/align.py`, numpy, mutual 10-NN, ZCA, episode bootstrap with 2,000 resamples) on embeddings of their own
models, and the DINO reference (`scripts/fdino.py`) on the dataset `ravediamond/so101_bowls_all_trimmed` @ `4e5c6fda8dc5ce2252214bc086181d3df8b594b0`.

## L2

Not applicable: no arm step.
