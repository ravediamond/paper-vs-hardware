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
    out = Path(tmp) / "result.json"
    subprocess.run(["python3", "-I", str(HERE / "scripts" / "score.py"), "--in", str(HERE / "data" / "chunks"), "--stats", str(HERE / "data" / "stats.json"), "--out", str(out)], check=True, stdout=subprocess.DEVNULL)
    got = dict(leaves(json.loads(out.read_text())))
full = dict(leaves(json.loads((E / "result_full.json").read_text())))
bad = [k for k in full if got.get(k) != full[k]]
check("result_full.json", not bad and set(got) == set(full), f"({len(full)} values recomputed from the stored chunks of 10 episodes, {len(bad)} differ)")
summary = json.loads((E / "summary.json").read_text())
sm = dict(leaves(summary))
bad = [k for k in sm if got.get(k, sm[k]) != sm[k]]
check("summary.json agrees with the recomputation wherever both have the key", not bad, f"({len(sm)} values, {len(bad)} differ)")
prim = summary["configs"]["H1_K8"]
check("G1 point estimate below the 0.85 bar (1 = yes)", prim["disagreement"]["auc"] < 0.85)
check("disagreement beats the elapsed-time null: lower bound above its upper bound (1 = yes)", prim["disagreement"]["ci95"][0] > prim["elapsed_time_null"]["ci95"][1])
check("ten held-out episodes", summary["n_episodes"] == 10)
print("the stored chunks in data/chunks are read: producing them needs the policy on the GPU (L1)")
print("L0", "PASS" if fails == 0 else f"FAIL ({fails})")
sys.exit(1 if fails else 0)
