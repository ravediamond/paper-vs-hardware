import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE / "expected"
fails = 0


def check(name, got, want, tol):
    global fails
    ok = abs(got - want) <= tol
    fails += not ok
    print(f"{'ok ' if ok else 'BAD'} {name}: {got:.6f} (want {want:.6f}, tol {tol})")


def leaves(d, prefix=""):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from leaves(v, f"{prefix}{k}.")
        elif isinstance(v, list) and v and isinstance(v[0], float):
            for i, x in enumerate(v):
                yield f"{prefix}{k}[{i}]", x
        elif isinstance(v, float):
            yield f"{prefix}{k}", v


def at(d, path):
    for part in path.replace("]", "").replace("[", ".").split("."):
        d = d[int(part)] if isinstance(d, list) else d[part]
    return d


with tempfile.TemporaryDirectory() as tmp:
    out = Path(tmp) / "a1_a2.json"
    args = ["python3", "-I", str(HERE / "scripts" / "eval_stats.py"), "--full"]
    args += [f"runs/full_s{k}" for k in range(3)] + ["--nofuture"] + [f"runs/nofuture_s{k}" for k in range(3)]
    args += ["--smolvla", "smolvla_heldout.json", "--out", str(out)]
    subprocess.run(args, cwd=E, check=True, stdout=subprocess.DEVNULL)
    got = json.loads(out.read_text())
want = json.loads((E / "a1_a2.json").read_text())
n = 0
for path, value in leaves(want):
    check(f"a1_a2.json {path}", at(got, path), value, 1e-12)
    n += 1
print(f"{n} numbers recomputed from the six run files and the SmolVLA reference")
check("A1 ratio La-JEPA over SmolVLA (rounded)", got["A1"]["ratio_full_over_smolvla"], 1.072, 0.0005)
check("A2 ratio no-future over full (rounded)", got["A2"]["ratio_nofuture_over_full"], 1.0009, 0.00005)
params = json.loads((E / "runs" / "full_s0" / "run.json").read_text())["params"]
check("trainable parameters, millions (README: 80.2)", params / 1e6, 80.2, 0.05)
print("L0", "PASS" if fails == 0 else f"FAIL ({fails})")
sys.exit(1 if fails else 0)
