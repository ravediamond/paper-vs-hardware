# Pins

- L0: Python 3, numpy, pandas, scipy.
- L1: `ghcr.io/ravediamond/lerobot-jetson:public` (transformers 5.5.4, torch 2.11.0); the logged 4B run used the harness image `lerobot-jetson:0.7.0-jp6.2` (11 GB memory cap).
- 8B judge `Qwen/Qwen3-VL-8B-Instruct` @ `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`; the 4B judge is `Qwen/Qwen3-VL-4B-Instruct` (revision not recorded).
- Rollouts `ravediamond/so101-bowls-policy-rollouts` @ `bad1c8ea363789f5f55f9098e775f7361a0f019f`.
