# Pins

- L0: Python 3 and numpy (`scripts/metrics.py` vendored from the research repository).
- L1: container `ghcr.io/ravediamond/lerobot-jetson:public` with `LEROBOT_SRC=image` (the `:rc` image of the G13b run no longer exists); torch and LeRobot as in `../../rig/REPRODUCIBILITY.md`.
- Policy `ravediamond/smolvla_2026-09-24_14-34-40` @ `c1d76f6`; dataset `ravediamond/so101_bowls_all`.
- FreeBar settings: alpha 10, lambda cap 5, decay 3, RTC beta 5, seed 0 (`data/study/meta.json`).
- Power: MAXN_SUPER for the timing (`expected/timing.json`).
