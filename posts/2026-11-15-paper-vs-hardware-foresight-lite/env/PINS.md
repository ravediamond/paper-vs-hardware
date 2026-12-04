# Pins

- L0: Python 3, numpy (`scripts/metrics.py` and `scripts/ws116_analyze.py` vendored from the research repository).
- L1: torch on the Orin NX 16 GB (heads, 16 GB limit noted in `scripts/score.py`), transformers for the two encoders; versions were not logged in the result files.
- Encoders: `facebook/vjepa2-vitl-fpc64-256`, `facebook/dinov3-vits16-pretrain-lvd1689m`, W1 `ravediamond/lewm-w2-so101-bowls` @ `d0336db6`.
- Data: `ravediamond/so101-bowls-policy-rollouts` @ `bad1c8ea363789f5f55f9098e775f7361a0f019f`; `armnet/armnetbench_v01_lerobot_so101` @ `1db69c82b589c7172ee31a6b8f7ef58d1fc2c663`.
