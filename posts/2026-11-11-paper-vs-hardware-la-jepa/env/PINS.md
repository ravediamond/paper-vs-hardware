# Pins

- L0: Python 3 standard library and numpy (through `scripts/eval_stats.py`).
- Training (`scripts/remote_run.sh`): `transformers==4.57.0`, `timm`, `einops`, `sentencepiece`; torch version not recorded in the run files.
- `facebookresearch/vjepa2` @ `204698b45b3712590f06245fbfba32d3be539812`; weights `vjepa2_1_vitl_dist_vitG_384.pt`.
- Dataset `ravediamond/so101_bowls_all_trimmed` @ `4e5c6fda8dc5ce2252214bc086181d3df8b594b0`.
- Hardware: a rented 24 GB GPU (vast.ai, WS-167).
