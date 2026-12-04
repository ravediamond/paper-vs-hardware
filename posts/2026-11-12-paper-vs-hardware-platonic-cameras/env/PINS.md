# Pins

- L0: Python 3 standard library.
- Metric code (`scripts/align.py`, `analyze.py`): Python 3 and numpy; no model code.
- Dataset: `ravediamond/so101_bowls_all_trimmed` @ `4e5c6fda8dc5ce2252214bc086181d3df8b594b0`.
- Encoders: ViT-Tiny, 192-dimensional latent, trained on rented vast.ai GPUs (versions were not recorded in `RESULTS.md`; weights and embeddings are not published).
- Pretrained reference: DINO (`scripts/fdino.py`), 384-dimensional features.
