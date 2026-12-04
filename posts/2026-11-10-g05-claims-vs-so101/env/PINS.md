# Pins

- L0: Python 3 standard library.
- L1: container `lerobot-jetson:0.7.0-jp6.2` (not published; the public image is `ghcr.io/ravediamond/lerobot-jetson:public`, LeRobot 0.6.2), LeRobot `main` @ `d490e472a5d1a207cfe0255caaaf74b6d66e4656` on `PYTHONPATH`.
- Policy: `lerobot/g05_so101` @ `59119185170fa3e08a43a508d8255a7b6d96ecc3`.
- Power mode: MAXN_SUPER (`expected/a2_latency.json`, key `power`), JetPack 6.2.
- Absent from the image: `causal_conv1d`, `flash-linear-attention`.
