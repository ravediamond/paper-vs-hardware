import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE / "data"
want = json.loads((HERE / "expected" / "summary.json").read_text())
fails = 0


def check(name, got, ref, tol):
    global fails
    ok = abs(got - ref) <= tol
    fails += not ok
    print(f"{'ok ' if ok else 'BAD'} {name}: {got:.4f} (want {ref}, tol {tol})")


def timed(path, key):
    rows = json.loads((D / path).read_text())["rows"]
    return [r[key] for r in rows if not r["warm"]]


for tag, key in (("eagle_default", "eagle_default_ms"), ("eagle_persistent", "eagle_persistent_ms")):
    total = timed(f"{tag}.json", "total_ms")
    check(f"{tag}: server median per chunk over the timed pairs, ms (recomputed)", float(np.median(total)), want[key], 0.05)
    check(f"{tag}: timed pairs", len(total), 50, 0)
    check(f"{tag}: warm-ups", len(json.loads((D / f"{tag}.json").read_text())["rows"]) - len(total), 20, 0)
check("eagle_default: server p95, ms (RESULT text 574.3)", float(np.percentile(timed("eagle_default.json", "total_ms"), 95)), 574.3, 0.05)
check("eagle_persistent: server p95, ms (RESULT text 599.1)", float(np.percentile(timed("eagle_persistent.json", "total_ms"), 95)), 599.1, 0.05)
check("eagle_default: client wall-clock median, ms (RESULT text 1313.4)", float(np.median(timed("eagle_default.json", "wall_ms"))), 1313.4, 0.05)
check("eagle_default: client wall-clock p95, ms (RESULT text 1343.5)", float(np.percentile(timed("eagle_default.json", "wall_ms"), 95)), 1343.5, 0.05)
p50 = float(re.search(r"p50 ([0-9.]+) ms", (D / "vlacpp_bench.log").read_text()).group(1))
check("vla.cpp pi0.5 p50 per chunk, ms (read from the bench log)", p50, want["vlacpp_pi05_ms"], 0.05)
check("E1 ratio, default (recomputed)", p50 / want["eagle_default_ms"], want["ratio_default"], 0.005)
check("E1 ratio, persistent graph (recomputed)", p50 / want["eagle_persistent_ms"], want["ratio_persistent"], 0.005)
check("E1 bar latency: vla.cpp median / 3, ms (recomputed)", p50 / want["bar_ratio"], want["bar_ms"], 0.05)
check("E1 fails: Eagle default is above the bar latency (1 = yes)", float(want["eagle_default_ms"] > want["bar_ms"]), 1, 0)
check("E2 ratio, EagleVLA pi0.5 over SmolVLA in vla.cpp (recomputed from the summary)", want["eagle_default_ms"] / want["smolvla_vlacpp_ms"], want["smolvla_ratio"], 0.005)
for tag in ("eagle_default", "eagle_persistent", "vlacpp"):
    text = (D / f"power_{tag}.txt").read_text()
    check(f"{tag}: MAXN_SUPER with the window open (1 = yes)", float("profile=MAXN_SUPER" in text and "window=open" in text), 1, 0)
print("the 238 ms of SmolVLA in vla.cpp is read from summary.json; it comes from the horizon-depth folder (237.5 ms, N = 10)")
print("L0", "PASS" if fails == 0 else f"FAIL ({fails})")
sys.exit(1 if fails else 0)
