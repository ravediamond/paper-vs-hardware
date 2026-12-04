# Pins

- L0: Python 3, numpy, pandas (`scripts/metrics.py` and `scripts/ws116_analyze.py` vendored from the research repository).
- L1: LeRobot container with SmolVLA (the logged run used the 0.7 image of the work-stack harness); torch and transformers versions are not in the result files.
- Checkpoint `ravediamond/smolvla_2026-09-24_14-34-40` @ `c1d76f627a559f488d9b043d20036171b3cca604`; chunk H = 50, re-plan every 10 frames.
- Rollouts `ravediamond/so101-bowls-policy-rollouts` @ `bad1c8ea363789f5f55f9098e775f7361a0f019f`; LLMD fit data `ravediamond/so101_bowls_all_trimmed` @ `4e5c6fda8dc5ce2252214bc086181d3df8b594b0`.
- Stall calibration: `data/stall_calibration.json` (robot day 2026-10-26).
