import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE / "expected"
fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(f"{'ok ' if ok else 'BAD'} {name} {detail}")


def close(name, got, want, tol):
    check(name, abs(got - want) <= tol, f"(got {got:.4f}, want {want}, tol {tol})")


def leaves(d, prefix=""):
    if isinstance(d, dict):
        for k, v in d.items():
            yield from leaves(v, f"{prefix}{k}.")
    elif isinstance(d, list):
        for i, v in enumerate(d):
            yield from leaves(v, f"{prefix}{i}.")
    else:
        yield prefix[:-1], d


with tempfile.TemporaryDirectory() as tmp:
    out = Path(tmp) / "score.json"
    subprocess.run(["python3", "-I", str(HERE / "scripts" / "score.py"), "--roll", str(HERE / "data" / "roll"), "--out", str(out)], check=True, stdout=subprocess.DEVNULL)
    got = json.loads(out.read_text())
for name in ("score.json", "summary.json"):
    want = dict(leaves(json.loads((E / name).read_text())))
    have = dict(leaves(got))
    bad = [k for k in want if k != "labels" and have.get(k) != want[k]]
    check(name, not bad and set(have) == set(want), f"({len(want) - 1} values recomputed from the 70 replay files in data/roll, {len(bad)} differ)")
a = got["auroc"]
close("fused ACC + LLMD AUROC (RESULT text 0.5627)", a["fused"][0], 0.5627, 0.00005)
close("fused CI low (0.3823)", a["fused"][1], 0.3823, 0.00005)
close("fused CI high (0.7291)", a["fused"][2], 0.7291, 0.00005)
close("LLMD alone AUROC (0.8127)", a["llmd"][0], 0.8127, 0.00005)
close("ACC alone AUROC (0.3655)", a["acc"][0], 0.3655, 0.00005)
t = got["threshold"]
close("false alarms on held-out successes (4 of 22)", t["fp"], 4, 0)
close("false-alarm rate (RESULT text 0.1818)", t["fpr"], 0.1818, 0.00005)
check("evaluation set is 47 episodes: 22 successes and 25 failures", got["n_eval"] == 47 and got["n_succ_eval"] == 22 and got["n_fail"] == 25)
check("fused does not beat elapsed time: its AUROC is below elapsed time's (RESULT text D3)", a["fused"][0] < a["elapsed"][0])
print("the per-chunk traces in data/roll are read: producing them needs SmolVLA replayed on the GPU (L1)")
print("L0", "PASS" if fails == 0 else f"FAIL ({fails})")
sys.exit(1 if fails else 0)
