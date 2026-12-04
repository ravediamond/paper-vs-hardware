# Pins

- L0: Python 3 and numpy (`scripts/analyze.py`, `scripts/metrics.py`, `scripts/ws116_analyze.py`; the last two are vendored from the research repository).
- L1: LeRobot container with SmolVLA (`scripts/entropy_error.py` hooks the cross-attention layers); the logged run used the 0.7 image of the work-stack harness, torch and transformers versions are not in the run log.
- Checkpoint: `ravediamond/smolvla_2026-09-24_14-34-40` @ `c1d76f627a559f488d9b043d20036171b3cca604` (step 20000).
- Dataset: `ravediamond/so101_bowls_all_trimmed` @ `4e5c6fda8dc5ce2252214bc086181d3df8b594b0`.
