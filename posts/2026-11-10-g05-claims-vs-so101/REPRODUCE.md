# Reproduce

Split: not stated in this folder ([SPLITS.md](../../SPLITS.md)); the test is a latency measurement on two earlier rollouts, not a held-out score.

## L0: check the numbers (seconds, CPU)

```bash
python3 l0_check.py
```
Expected: every line `ok`, last line `L0 PASS`. `expected/a2_latency.json` holds the summary only (median, p90, min, max, peak
torch memory), not the 50 call times, so each number is read, not recomputed.

## L1: rerun the timing

Orin NX 16 GB at MAXN_SUPER (the script refuses to run in another power mode; setting it needs root on the rig), container
`lerobot-jetson:0.7.0-jp6.2` with LeRobot `main` at `d490e472a5d1a207cfe0255caaaf74b6d66e4656` on `PYTHONPATH`, policy
`lerobot/g05_so101` @ `59119185170fa3e08a43a508d8255a7b6d96ecc3`. About 15 min for 55 calls per system (8.7 s and 6.2 s each).

```bash
python scripts/s2_swap_probe.py frames
python scripts/s2_latency.py --policy lerobot/g05_so101 --revision 59119185170fa3e08a43a508d8255a7b6d96ecc3 \
  --frames outputs/s2/frames.npz --out out/a2_latency.json --power "$(nvpmodel -q | head -1)" --stream-bf16
```
Tolerance: timings within 10 % of the medians in `expected/a2_latency.json` (`rig/REPRODUCIBILITY.md`). The image
`0.7.0-jp6.2` is not the public `:public` image (LeRobot 0.6.2); it is not published, so this L1 is not
reproducible from the public container.

## L2

Not applicable: no arm step.

## Protocol

There is no `PROTOCOL.md` in this folder: the post reports one measurement and states no release claim as tested. The bar it was read against (System 2
median above 1,500 ms drops the arm gates) lives in the research repository's prompt for WS-062, not here.
