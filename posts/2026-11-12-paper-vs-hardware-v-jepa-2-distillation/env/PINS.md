# Pins

- L0: Python 3 standard library.
- Comparison scripts: Python 3 and numpy.
- Training and latency: torch, transformers (`ViTModel`), omegaconf, hydra; the training image was the W1 environment (transformers 5.19.0 loads W1 strictly, `rig/w1/L1_W1.md`); exact torch version not recorded in the expected files.
- Teacher: V-JEPA 2 ViT-L (`facebookresearch/vjepa2`), frozen; random-initialised ViT-L of the same shape for the control.
- Hardware: RTX A4000 (D1 student, 7,101 s) and a second rented GPU (random-teacher student); latency on the Orin NX 16 GB.
- Dataset: `ravediamond/so101_bowls_all_trimmed` @ `4e5c6fda8dc5ce2252214bc086181d3df8b594b0`.
