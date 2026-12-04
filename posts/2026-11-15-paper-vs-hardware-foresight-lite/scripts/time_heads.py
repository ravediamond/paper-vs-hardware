"""WS-251 I2: per-step head-only latency on the Orin (BARS.md resolution: "I2 latency is head only"), run in the maxn window.
  python time_heads.py --out results/latency.json [--n 2000]
Same MLP as score.py (Linear(D,256)-ReLU-Linear-Sigmoid), batch 1, fp32, CUDA synchronised, 200 warm-up calls; median and
p90 of n timed calls per input width: lewm 192, vjepa2 2048, dinov3 768. Also writes nvpmodel -q output for the window check.
"""
import argparse, json, subprocess, time
import numpy as np
import torch, torch.nn as nn

DIMS = {"lewm": 192, "vjepa2": 2048, "dinov3": 768}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=2000)
    a = ap.parse_args()
    torch.manual_seed(0)
    res = {"nvpmodel": subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True).stdout.strip(),
           "time": time.strftime("%F %T"), "n": a.n}
    for name, d in DIMS.items():
        m = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Linear(256, 1), nn.Sigmoid()).cuda().eval()
        x = torch.randn(1, d, device="cuda")
        ts = []
        with torch.no_grad():
            for i in range(200 + a.n):
                torch.cuda.synchronize(); t0 = time.perf_counter()
                m(x); torch.cuda.synchronize()
                if i >= 200:
                    ts.append((time.perf_counter() - t0) * 1e3)
        res[name] = {"median_ms": float(np.median(ts)), "p90_ms": float(np.percentile(ts, 90))}
    res["I2"] = {"vjepa2_over_lewm_median": res["vjepa2"]["median_ms"] / res["lewm"]["median_ms"], "bar": 5.0}
    res["I2"]["verdict"] = "pass" if res["I2"]["vjepa2_over_lewm_median"] >= 5.0 else "fail"
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res["I2"]))


if __name__ == "__main__":
    main()
