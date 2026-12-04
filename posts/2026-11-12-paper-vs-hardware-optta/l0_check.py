import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE / "expected"
fails = 0


def check(name, got, want, tol=0.0):
    global fails
    ok = abs(got - want) <= tol
    fails += not ok
    print(f"{'ok ' if ok else 'BAD'} {name}: {got} (want {want}, tol {tol})")


def flat(d, prefix=""):
    if isinstance(d, dict):
        for k, v in d.items():
            yield from flat(v, f"{prefix}{k}.")
    elif isinstance(d, list):
        for i, v in enumerate(d):
            yield from flat(v, f"{prefix}{i}.")
    elif isinstance(d, (int, float)) and not isinstance(d, bool):
        yield prefix[:-1], d


with tempfile.TemporaryDirectory() as tmp:
    out = Path(tmp) / "summary.json"
    subprocess.run(["python3", "-I", str(HERE / "scripts" / "aggregate.py"), str(out)], check=True)
    got = dict(flat(json.loads(out.read_text())))
want = dict(flat(json.loads((E / "summary.json").read_text())))
for key, value in want.items():
    check(f"summary.json {key}", got[key], value)
print(f"{len(want)} numbers recomputed from the 11 per-run files in expected/h2/")
check("keys only in the recomputation", len(set(got) - set(want)), 0)
h2 = json.loads((E / "summary.json").read_text())["H2"]
check("H2 OpTTA minus AdaJEPA, pp (recomputed above)", h2["optta_minus_adajepa"]["pp"], -2.0)
check("H2 verdict is fail (1 = fail)", float(h2["verdict"]["word"] == "fail"), 1)
h4 = json.loads((E / "h4.json").read_text())
h4m = json.loads((E / "h4_maxn.json").read_text())
check("H4 adaptation step at 25 W, ms (read, not recomputed)", h4["median_ms"], 23.46, 0.005)
check("H4 adaptation step at MAXN_SUPER, ms (read)", h4m["median_ms"], 14.66, 0.005)
h3 = json.loads((E / "h3.json").read_text())["summary"]
check("H3 dark frozen false-alarm rate (read; per-rollout scores are not in expected/)", h3["dark"]["frozen"]["fa"], 26 / 44, 1e-12)
check("H3 dark adapted false-alarm rate (read)", h3["dark"]["adapt"]["fa"], 0.0)
print("L0", "PASS" if fails == 0 else f"FAIL ({fails})")
sys.exit(1 if fails else 0)
