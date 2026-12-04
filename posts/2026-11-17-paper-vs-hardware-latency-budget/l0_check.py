import collections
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
    subprocess.run(["python3", "-I", str(HERE / "code" / "analyze.py"), tmp], check=True, stdout=subprocess.DEVNULL)
    got = dict(leaves(json.loads((Path(tmp) / "verdict.json").read_text())))
want = dict(leaves(json.loads((E / "summary.json").read_text())))
bad = [k for k in want if got.get(k) != want[k]]
check("summary.json", not bad and set(got) == set(want), f"({len(want)} values recomputed from expected/rows.jsonl and the latency files, {len(bad)} differ)")
rows = [json.loads(line) for line in (E / "rows.jsonl").read_text().splitlines() if line]
k = collections.Counter()
n = collections.Counter()
for r in rows:
    key = f"{r['row']}_{r['cond']}"
    k[key] += int(r["success"])
    n[key] += 1
summary = json.loads((E / "summary.json").read_text())["rows"]
for key, v in summary.items():
    check(f"{key}: successes of {v['n']} seeds counted from the rows", k[key] == v["k"] and n[key] == v["n"], f"({k[key]} of {n[key]}, summary {v['k']} of {v['n']})")
check("seeds 1000 to 1049", sorted({r["seed"] for r in rows if r["row"] == "R10"}) == list(range(1000, 1050)))
print("per-episode outcomes are read from expected/rows.jsonl: rerunning them is L1 (Push-T simulation with the diffusion checkpoint)")
print("L0", "PASS" if fails == 0 else f"FAIL ({fails})")
sys.exit(1 if fails else 0)
