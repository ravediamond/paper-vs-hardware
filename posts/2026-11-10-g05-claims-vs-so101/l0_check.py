import json
import sys
from pathlib import Path

E = Path(__file__).resolve().parent / "expected"
r = json.loads((E / "a2_latency.json").read_text())
fails = 0


def check(name, got, want, tol):
    global fails
    ok = abs(got - want) <= tol
    fails += not ok
    print(f"{'ok ' if ok else 'BAD'} {name}: {got} (post: {want}, tol {tol})")


check("System 2 median, ms (read, not recomputed: the 50 call times are not stored)", r["system2"]["p50_ms"], 8727.9, 0.05)
check("System 1 median, ms (read, not recomputed)", r["system1"]["p50_ms"], 6222.6, 0.05)
check("timed calls (read)", r["calls"], 50, 0)
check("warm-up calls (read)", r["warmup"], 5, 0)
check("power mode is MAXN_SUPER (1 = yes)", float(r["label"] == "MAXN_SUPER"), 1, 0)
print("L0", "PASS" if fails == 0 else f"FAIL ({fails})")
sys.exit(1 if fails else 0)
